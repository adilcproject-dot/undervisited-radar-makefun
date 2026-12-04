#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in and writes a
ranked list of at most 10 game ids to /output/<id>.out: the eligible
games (under 25,000 total visits) predicted to pass 100,000 visits
within the 30 days after the snapshot, likeliest first.

Method: for each eligible game, fit a robust Theil-Sen line to the log
of its post-release daily visits, shrink the slope toward a prior of
0.05/day, project 30 days geometrically from the fitted level, and
scale the projection by quality signals (favorites share, session
length, age, recent acceleration). The number of picks follows the
week kind, read from the platform-wide drift of established games.
"""

import json
import math
import os
import sys

ELIGIBLE_MAX = 25000
TARGET = 100000
HORIZON_DAYS = 30
PRIOR_SLOPE = 0.05
SLOPE_MAX = 0.12
SHORT_SLOPE_MAX = 0.09
SESSION_BONUS_MIN = 8.0


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def theil_sen(xs, ys):
    """Robust slope (median of pairwise slopes) and intercept."""
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if dx:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return 0.0, ys[0] if ys else 0.0
    slope = median(slopes)
    intercept = median([y - slope * x for x, y in zip(xs, ys)])
    return slope, intercept


def _as_int(value, default=0):
    """Coerce a JSON value to int; anything else becomes default."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return default


def _as_number(value, default=0.0):
    """Coerce a JSON value to float; anything else becomes default."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def validate_snapshot(snapshot):
    """Return a clean list of game records from a raw snapshot.

    Malformed records are dropped and out-of-range fields are clamped,
    so a broken snapshot degrades to fewer picks instead of a crash:
    favorites never exceeds visits, no count goes negative, and
    days_since_release is at least 1. A snapshot that is not an object
    yields an empty list.
    """
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []
    clean = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        visits = max(_as_int(game.get("visits")), 0)
        favorites = min(max(_as_int(game.get("favorites")), 0), visits)
        daily = game.get("daily_visits")
        if not isinstance(daily, list) or not daily:
            continue
        daily = [max(_as_int(v), 0) for v in daily]
        clean.append({
            "id": gid,
            "visits": visits,
            "favorites": favorites,
            "avg_session_min": max(_as_number(game.get("avg_session_min")), 0.0),
            "days_since_release": max(_as_int(game.get("days_since_release"), 1), 1),
            "daily_visits": daily,
        })
    return clean


def post_release_window(game):
    """Daily counts after release (pre-release days are 0)."""
    daily = game.get("daily_visits") or []
    age = game.get("days_since_release") or 1
    if age < len(daily):
        return daily[len(daily) - age:]
    return list(daily)


def fit_level_slope(window):
    """Theil-Sen fit on log daily visits; returns (level, slope)."""
    n = len(window)
    if n == 0:
        return 0.0, 0.0
    xs = list(range(n))
    ys = [math.log(max(v, 1)) for v in window]
    slope, intercept = theil_sen(xs, ys)
    # Shrink toward the prior: a single week of data is noisy.
    slope = 0.5 * slope + 0.5 * PRIOR_SLOPE
    cap = SHORT_SLOPE_MAX if n <= 4 else SLOPE_MAX
    slope = max(0.0, min(cap, slope))
    # Refit the level at the final slope so the level matches the slope.
    level_log = median([y - slope * x for x, y in zip(xs, ys)])
    return math.exp(level_log + slope * (n - 1)), slope


def quality_multiplier(game):
    """Scale the projection by staying-power signals."""
    visits = max(game.get("visits") or 0, 1)
    fav_share = (game.get("favorites") or 0) / visits
    mult = 1.0 + min(fav_share, 0.20) * 1.5
    if (game.get("avg_session_min") or 0.0) > SESSION_BONUS_MIN:
        mult *= 1.10
    age = game.get("days_since_release") or 1
    if age <= 7:
        mult *= 1.10
    elif age <= 14:
        mult *= 1.05
    window = post_release_window(game)
    if len(window) >= 6:
        recent = sum(window[-3:]) / 3.0
        prior = sum(window[-6:-3]) / 3.0
        if prior > 0:
            accel = recent / prior
            mult *= 1.0 + 0.20 * min(max(accel - 1.0, 0.0), 1.0)
    return mult


def short_history_projection(game, window):
    """Projection for a game with at most 4 days of history.

    A trend fitted to 1-4 points is mostly noise, and the launch days
    are inflated: a three-day-old game already doing 2,500 visits a
    day can look like a sure breakout under any assumed growth rate,
    yet most such launches fade within days. So this estimator takes
    no growth at all: the level is the most recent day alone, the
    run-rate the game has actually reached, projected flat for 30
    days. Young launches stay in the running only when their current
    run-rate alone is close to the target.
    """
    level = window[-1]
    future = level * HORIZON_DAYS
    total = (game.get("visits") or 0) + future
    return total * quality_multiplier(game)


def project_total(game):
    """Projected visits 30 days out, adjusted by quality."""
    window = post_release_window(game)
    if len(window) <= 4:
        return short_history_projection(game, window)
    level, slope = fit_level_slope(window)
    if slope <= 1e-9:
        future = level * HORIZON_DAYS
    else:
        r = math.exp(slope)
        future = level * r * (r ** HORIZON_DAYS - 1.0) / (r - 1.0)
    total = (game.get("visits") or 0) + future
    return total * quality_multiplier(game)


def week_drift(games):
    """Median last-week / prior-week ratio over established games."""
    ratios = []
    for game in games:
        if (game.get("visits") or 0) < ELIGIBLE_MAX:
            continue
        daily = game.get("daily_visits") or []
        if len(daily) < 14:
            continue
        prior = sum(daily[:7]) / 7.0
        recent = sum(daily[7:]) / 7.0
        if prior > 0:
            ratios.append(recent / prior)
    if not ratios:
        return 1.0
    return median(ratios)


def pick_count(drift):
    """How many games to name, from the platform-wide drift.

    Calibrated on the practice weeks: empty weeks drift near 0.84-0.86,
    quiet weeks near 0.92-0.97, normal weeks near 1.00-1.03, and viral
    weeks above 1.20, so the cutoffs sit between those clusters.
    """
    if drift >= 1.10:
        return 10
    if drift >= 0.985:
        return 8 if drift >= 1.015 else 6
    if drift >= 0.89:
        return 2
    return 0


def rank_snapshot(snapshot):
    games = validate_snapshot(snapshot)
    scored = []
    for game in games:
        if (game.get("visits") or 0) >= ELIGIBLE_MAX:
            continue
        projected = project_total(game)
        if projected >= TARGET:
            scored.append((projected, game.get("id")))
    scored.sort(key=lambda item: (-item[0], item[1]))
    count = pick_count(week_drift(games))
    return [gid for _, gid in scored[:count]]


def find_input():
    if len(sys.argv) > 1:
        return sys.argv[1]
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if names:
            return os.path.join(in_dir, names[0])
    return None


def main():
    in_path = find_input()
    if not in_path:
        return 1
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    base = os.path.basename(in_path)
    if base.endswith(".in"):
        base = base[:-3]
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, base + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
