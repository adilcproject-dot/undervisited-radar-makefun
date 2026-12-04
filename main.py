#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

For every snapshot in /input (<id>.in) this program writes a ranked list of
at most ten eligible game ids to /output/<id>.out, likeliest breakout first.
An eligible game is one with under 25,000 total visits; a breakout is an
eligible game that reaches 100,000 visits within the 30 days after the
snapshot.

How it works:

* Growth is estimated on the log scale.  For each game a robust straight
  line is fitted through log(1 + daily visits) against the day index with
  the Theil-Sen estimator -- the median of all pairwise slopes -- using
  only the days since the game's release, so the zeros from before launch
  do not drag the estimate down.  The fitted value at the last day is the
  game's current level; using the fitted value instead of the raw last day
  keeps a single-day spike that fades from hijacking the forecast.
* A slope read off four or fewer days is not trusted at face value: it is
  capped, because a handful of points cannot support a steep daily rate.
  The slope is then shrunk towards a prior of 5% a day, with the weight on
  the data growing with the length of the history, and clipped to the range
  0% to 12% a day.
* The game is projected 30 days forward from its fitted level at that rate
  and the result is added to its current total visits.
* The projection is multiplied by a quality factor: games whose visits turn
  into favorites more often, and games with longer average sessions, are
  more likely to keep their players, so they are scored higher; fresh
  launches that already draw a crowd get a small youth bonus on top.
  Only games whose adjusted projection reaches 100,000 are kept.
* The kind of week is read off the established games (25,000 visits or
  more): the median ratio of their visits in the last week to the week
  before.  A falling platform means a dead week (answer with an empty
  list) or a quiet week (two picks); a flat one means a normal week (six
  picks, eight when the platform is clearly rising inside the normal
  band); a rising platform means a viral week (ten picks).  When the ratio
  lands in the no-man's-land between the weakest quiet week and the
  strongest dead week seen in practice, the median growth slope across all
  games breaks the tie.

The program is deterministic: no randomness anywhere, and ties are broken
by game id, so two runs over the same snapshot write identical bytes.
Only the Python standard library is used.
"""

import json
import math
import os
import statistics

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

ELIGIBLE_MAX = 25_000
BREAKOUT_TARGET = 100_000
HORIZON_DAYS = 30

PRIOR_RATE = 0.05
MAX_RATE = 0.12
SHRINK_TOP = 0.8
SHRINK_HALF = 6.0
YOUNG_DAYS = 4
YOUNG_SLOPE_CAP = 0.10

FAVORITE_WEIGHT = 4.0
SESSION_BONUS = 0.3
SESSION_BASE = 8.0
SESSION_SPAN = 12.0
YOUTH_BONUS = 0.2
YOUTH_HALF_LIFE = 45.0

DEAD_BELOW = 0.865
DEAD_ABOVE = 0.919
DEAD_SLOPE = -0.014
QUIET_BELOW = 0.985
VIRAL_FROM = 1.10
RISING_NORMAL_FROM = 1.015
PICKS_QUIET = 2
PICKS_NORMAL = 6
PICKS_RISING_NORMAL = 8
PICKS_VIRAL = 10


def theil_sen_fit(log_values):
    """Robust line through log values: (slope, fitted value at last day).

    The slope is the median of all pairwise slopes; the intercept is the
    median of the residuals, so one wild day cannot move the line.
    """
    n = len(log_values)
    if n == 1:
        return 0.0, log_values[0]
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((log_values[j] - log_values[i]) / (j - i))
    slope = statistics.median(slopes)
    intercept = statistics.median(
        [log_values[i] - slope * i for i in range(n)]
    )
    return slope, intercept + slope * (n - 1)


def release_window(game):
    """Daily counts since release: the game's real history, no pre-launch zeros."""
    daily = game.get("daily_visits") or []
    days = game.get("days_since_release") or 1
    keep = max(1, min(days, len(daily))) if daily else 1
    return daily[-keep:] if daily else [0]


def platform_ratio(games):
    """Median last-week / previous-week visits ratio over established games."""
    ratios = []
    for game in games:
        if game.get("visits", 0) < ELIGIBLE_MAX:
            continue
        daily = game.get("daily_visits") or []
        half = len(daily) // 2
        if half == 0:
            continue
        before = sum(daily[:half])
        after = sum(daily[half:])
        if before > 0:
            ratios.append(after / before)
    return statistics.median(ratios) if ratios else 1.0


def median_slope(games):
    """Median Theil-Sen slope across every game in the snapshot."""
    slopes = []
    for game in games:
        window = release_window(game)
        slope, _ = theil_sen_fit([math.log1p(v) for v in window])
        slopes.append(slope)
    return statistics.median(slopes) if slopes else 0.0


def daily_rate(game):
    """Shrunk, capped daily growth rate and fitted current level of a game."""
    window = release_window(game)
    slope, fitted_log = theil_sen_fit([math.log1p(v) for v in window])
    if len(window) <= YOUNG_DAYS:
        slope = min(slope, YOUNG_SLOPE_CAP)
    history = len(window) - 1
    weight = SHRINK_TOP * history / (history + SHRINK_HALF)
    rate = weight * slope + (1.0 - weight) * PRIOR_RATE
    rate = min(max(rate, 0.0), MAX_RATE)
    level = max(math.expm1(fitted_log), 0.0)
    return rate, level


def projected_total(game):
    """Projected visits after 30 days, adjusted by quality, or None."""
    visits = game.get("visits", 0)
    if visits >= ELIGIBLE_MAX:
        return None
    rate, level = daily_rate(game)
    if rate > 1e-12:
        growth = level * ((1.0 + rate) ** HORIZON_DAYS - 1.0) / rate
    else:
        growth = level * HORIZON_DAYS
    total = visits + growth
    favorites = game.get("favorites", 0)
    share = favorites / visits if visits > 0 else 0.0
    session = game.get("avg_session_min", 0.0)
    session_factor = 1.0 + SESSION_BONUS * min(
        1.0, max(0.0, session - SESSION_BASE) / SESSION_SPAN
    )
    youth_factor = 1.0 + YOUTH_BONUS * math.exp(
        -game.get("days_since_release", 1) / YOUTH_HALF_LIFE
    )
    adjusted = total * (1.0 + FAVORITE_WEIGHT * share) * session_factor * youth_factor
    if adjusted < BREAKOUT_TARGET:
        return None
    return adjusted


def pick_limit(drift, slope):
    """How many games to pick for this week's platform drift, or 0 for dead."""
    if drift < DEAD_BELOW:
        return 0
    if drift < DEAD_ABOVE:
        return 0 if slope < DEAD_SLOPE else PICKS_QUIET
    if drift < QUIET_BELOW:
        return PICKS_QUIET
    if drift < VIRAL_FROM:
        return PICKS_RISING_NORMAL if drift >= RISING_NORMAL_FROM else PICKS_NORMAL
    return PICKS_VIRAL


def rank_snapshot(snapshot):
    """Ranked list of game ids for one snapshot, likeliest breakout first."""
    games = snapshot.get("games", [])
    drift = platform_ratio(games)
    slope = median_slope(games)
    limit = pick_limit(drift, slope)
    if limit == 0:
        return []
    scored = []
    for game in games:
        value = projected_total(game)
        if value is not None:
            scored.append((value, game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for _, game_id in scored[:limit]]


def process_file(input_path, output_path):
    """Read one snapshot, write its ranked answer."""
    with open(input_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    picks = rank_snapshot(snapshot)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump({"ranked": picks}, handle)
        handle.write("\n")


def main():
    if not os.path.isdir(INPUT_DIR):
        return
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(INPUT_DIR)):
        if not name.endswith(".in"):
            continue
        process_file(
            os.path.join(INPUT_DIR, name),
            os.path.join(OUTPUT_DIR, name[:-3] + ".out"),
        )


if __name__ == "__main__":
    main()
