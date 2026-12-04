#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in (or a path given on the command
line) and writes {"ranked": [...]} to /output/<id>.out.

Method, in brief:
  1. Classify the week from the drift of established games (>= 25k visits):
     median ratio of last-week over previous-week daily visits. A dead week
     (drift far below 1) yields an empty list; quiet / normal / viral weeks
     yield 2 / 6 (8 when drift is a touch above 1) / 10 picks.
  2. For every eligible game (< 25k visits) fit a robust Theil-Sen line to
     log daily visits over its post-release window only, take the fitted
     level on the last day, shrink the slope toward a 0.05/day prior and
     clamp it, then project the next 30 days geometrically.
  3. Scale the projection by quality signals: share of visits that became
     favorites (steeper curve when history is short), long average sessions,
     young age, and recent acceleration (last 3 days vs the 3 before).
  4. Keep only games whose adjusted projection reaches 100k visits and rank
     them best first.

Standard library only. Deterministic: no randomness, no wall-clock use, no
dict-order dependence (all selections sort explicitly).
"""

import json
import math
import os
import sys

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
ELIGIBLE_MAX = 25000
TARGET = 100000
HORIZON = 30
PRIOR_SLOPE = 0.05

# Week classification on the median established-game drift.
DEAD_BELOW = 0.89
QUIET_BELOW = 0.985
VIRAL_AT = 1.10
NORMAL_WIDE_AT = 1.015


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 1.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def theil_sen(xs, ys):
    """Median pairwise slope; None when fewer than two points."""
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx = xs[j] - xs[i]
            if dx:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return None
    return median(slopes)


def post_release_window(game):
    """Daily counts since release (at most the 14 stored days)."""
    daily = game.get("daily_visits") or []
    age = game.get("days_since_release") or 1
    if age < 1:
        age = 1
    n = min(len(daily), age)
    return daily[len(daily) - n:] if n > 0 else []


def fit_level_and_slope(window):
    """Theil-Sen fit on log daily visits.

    Returns (level, slope, n_used): level is the fitted daily visits on the
    last day, read off a line whose intercept is refit at the FINAL
    (shrunk/clamped) slope; slope is the raw log/day slope; n_used counts
    the positive days that entered the fit.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(window) if v > 0]
    if not pts:
        return 0.0, 0.0, 0
    if len(pts) == 1:
        return float(window[pts[0][0]]), 0.0, 1
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    slope = theil_sen(xs, ys)
    if slope is None:
        slope = 0.0
    final = adjusted_slope(slope, len(pts))
    # Refit the intercept at the final slope, then read the line off at the
    # last observed day. Using the raw slope here would inflate the level
    # whenever the raw slope is steep and then clamped.
    intercept = median([y - final * x for x, y in pts])
    last_t = pts[-1][0]
    level = math.exp(intercept + final * last_t)
    return level, slope, len(pts)


def adjusted_slope(raw, n):
    """Shrink toward the prior and clamp; short histories get tighter caps."""
    if n <= 2:
        return 0.06
    shrunk = (n * raw + 4.0 * PRIOR_SLOPE) / (n + 4.0)
    if n <= 4:
        # Four or fewer days cannot support a steep sustained climb: a
        # launch spike looks exactly like one. Cap short-history slopes
        # at 0.075/day instead of 0.10.
        cap = 0.075
    else:
        cap = 0.12
    if shrunk < 0.0:
        return 0.0
    if shrunk > cap:
        return cap
    return shrunk


def project_30_days(level, log_slope):
    """Sum of geometrically growing daily visits over the next 30 days."""
    if level <= 0.0:
        return 0.0
    factor = math.exp(log_slope)
    if factor <= 1.0:
        return level * HORIZON
    total = 0.0
    day = level
    for _ in range(HORIZON):
        day *= factor
        total += day
    return total


def quality_multiplier(game, n_hist):
    """Product of quality signals, each >= 1 (or 1 when the signal is flat)."""
    visits = max(1, game.get("visits") or 0)
    fav_share = (game.get("favorites") or 0) / visits

    # Favorites: a rising share means staying power; the curve is steeper
    # when there is little history to judge the trend by.
    steep = 1.0 + 1.5 * (14 - n_hist) / 14.0
    fav_mult = 1.0 + steep * 9.0 * max(0.0, fav_share - 0.035)
    # With almost no trend to read, a high favorite share alone must not
    # double the projection: a two-day launch spike is usually a spike.
    cap = 1.6 if n_hist <= 2 else 2.2
    if fav_mult > cap:
        fav_mult = cap

    # Session length: sessions over 8 minutes earn a growing bonus.
    session = game.get("avg_session_min") or 0.0
    sess_mult = 1.0 + 0.015 * max(0.0, session - 8.0)
    if sess_mult > 1.25:
        sess_mult = 1.25

    # Young games have more runway left.
    age = game.get("days_since_release") or 99
    age_mult = 1.0 + 0.12 * max(0.0, (21 - age) / 21.0)

    return fav_mult * sess_mult * age_mult


def acceleration_bonus(window):
    """Last-3-days mean vs the 3 days before; 1.0 when flat or too short."""
    if len(window) < 6:
        return 1.0
    recent = sum(window[-3:]) / 3.0
    before = sum(window[-6:-3]) / 3.0
    if before <= 0:
        return 1.0
    acc = recent / before
    bonus = 1.0 + 0.30 * min(max(acc - 1.0, 0.0), 1.5)
    if bonus > 1.45:
        bonus = 1.45
    return bonus


def week_plan(games):
    """(pick_count, dead) from the drift of established games."""
    ratios = []
    for g in games:
        if (g.get("visits") or 0) >= ELIGIBLE_MAX:
            daily = g.get("daily_visits") or []
            if len(daily) >= 14:
                first = sum(daily[:7])
                second = sum(daily[7:])
                if first > 0:
                    ratios.append(second / first)
            elif len(daily) >= 4:
                half = len(daily) // 2
                first = sum(daily[:half])
                second = sum(daily[half:])
                if first > 0:
                    ratios.append(second / first)
    drift = median(ratios)
    if drift < DEAD_BELOW:
        return 0, True
    if drift < QUIET_BELOW:
        return 2, False
    if drift < VIRAL_AT:
        return (8 if drift >= NORMAL_WIDE_AT else 6), False
    return 10, False


def forecast(game):
    """Adjusted 30-day projection; None when the game cannot reach 100k."""
    window = post_release_window(game)
    level, raw_slope, n_used = fit_level_and_slope(window)
    if level <= 0.0:
        return None
    slope = adjusted_slope(raw_slope, n_used)
    future = project_30_days(level, slope)
    total = (game.get("visits") or 0) + future
    adjusted = total * quality_multiplier(game, n_used)
    adjusted *= acceleration_bonus(window)
    if adjusted < TARGET:
        return None
    return adjusted


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    pick_count, dead = week_plan(games)
    if dead or pick_count == 0:
        return []
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= ELIGIBLE_MAX:
            continue
        score = forecast(g)
        if score is not None:
            scored.append((score, str(g["id"])))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:pick_count]]


def find_case():
    """Resolve (input_path, output_path) from argv or the /input directory."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        src = sys.argv[1]
        name = os.path.basename(src)
        stem = name[:-3] if name.endswith(".in") else name
        return src, os.path.join(OUTPUT_DIR, stem + ".out")
    names = sorted(n for n in os.listdir(INPUT_DIR) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in /input")
    stem = names[0][:-3]
    return os.path.join(INPUT_DIR, names[0]), os.path.join(OUTPUT_DIR, stem + ".out")


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
