#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits
in the 30 days after a snapshot.

Method, in brief: for every eligible game (visits < 25,000) fit a robust
Theil-Sen line to the log of its post-release daily visits, project that line
30 days forward geometrically, add current visits, and scale the total by
quality signals (favorite share, session length, youth). Games whose adjusted
projection reaches 100,000 become candidates, best first. How many to list
depends on the week's character, read off the established games: the median
ratio of last-week to prior-week daily visits tells whether the platform is
dead, quiet, normal or viral, and each kind gets its own list size.
"""

import json
import math
import os
import statistics

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

ELIGIBLE_MAX = 25000
TARGET = 100000
HORIZON = 30
MAX_PICKS = 10

# Week character, keyed by the platform drift of established games.
DRIFT_DEAD = 0.89      # below this: nothing breaks out, answer []
DRIFT_QUIET = 0.99     # below this: quiet week
DRIFT_VIRAL = 1.12     # at/above this: viral week
DRIFT_NORMAL_BOOST = 1.015  # normal week at/above this: 8 picks, else 6

PICKS_QUIET = 2
PICKS_NORMAL = 6
PICKS_NORMAL_STRONG = 8
PICKS_VIRAL = 10

# Slope handling for the log-linear fit.
SLOPE_PRIOR = 0.05        # per day, shrunk toward when evidence is thin
SLOPE_PRIOR_SHORT = 0.06  # histories of 2 days or fewer: a single big day
# is usually a spike that fades, so trust no steep climb from it at all
SLOPE_CAP = 0.12
SLOPE_CAP_SHORT = 0.075   # history of 4 days or fewer: a 4-day ramp that
# is still steep usually fades too, so cap its climb well below the full cap
PRIOR_WEIGHT_DAYS = 4.0   # evidence weight n / (n + this)

# Recent-acceleration bonus: mean of the last 3 days over the 3 before
# them. A decaying one-day spike scores near 1 here (its last 3 days are
# far below the spike), while a game still climbing scores well above 1.
ACCEL3_BONUS = 0.35


def median(xs):
    return statistics.median(xs) if xs else 0.0


def theil_sen(xs, ys):
    """Robust line fit: median pairwise slope, median intercept."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.0, ys[0]
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    slope = median(slopes)
    intercept = median([y - slope * x for x, y in zip(xs, ys)])
    return slope, intercept


def platform_drift(games):
    """Median last-week / prior-week daily-visits ratio among established games."""
    ratios = []
    for g in games:
        if g.get("visits", 0) < ELIGIBLE_MAX:
            continue
        daily = g.get("daily_visits") or []
        if len(daily) < 4:
            continue
        half = len(daily) // 2
        before = sum(daily[:half])
        after = sum(daily[half:])
        if before > 0:
            ratios.append(after / before)
    return median(ratios)


def week_pick_count(drift):
    if drift < DRIFT_DEAD:
        return 0
    if drift < DRIFT_QUIET:
        return PICKS_QUIET
    if drift < DRIFT_VIRAL:
        return PICKS_NORMAL_STRONG if drift >= DRIFT_NORMAL_BOOST else PICKS_NORMAL
    return PICKS_VIRAL


def quality_multiplier(game, n_days):
    """Scale for staying power: favorites share, session length, youth.

    With only a few days of history the trend says almost nothing, so the
    favorites share has to carry the judgement: a new launch few players
    bothered to favorite is a spike, not a breakout. Its curve is therefore
    much steeper than for games with a proven trend.
    """
    visits = max(1, game.get("visits", 0))
    fav_share = game.get("favorites", 0) / visits
    if n_days <= 4:
        mult = 1.0 + 6.0 * (fav_share - 0.055)
        mult = min(1.60, max(0.70, mult))
    else:
        mult = 1.0 + 2.5 * (fav_share - 0.055)
        mult = min(1.30, max(0.85, mult))

    session = game.get("avg_session_min", 0) or 0
    if session > 8:
        mult *= 1.0 + min(0.10, 0.006 * (session - 8))

    age = game.get("days_since_release", 99) or 99
    if age <= 3:
        mult *= 1.12
    elif age <= 7:
        mult *= 1.06
    elif age <= 14:
        mult *= 1.02

    if n_days >= 6:
        # Recent acceleration, spike-robust: last 3 days vs the 3 before.
        window = game.get("daily_visits") or []
        start = max(0, len(window) - (game.get("days_since_release", 1) or 1))
        recent = window[start:]
        before = sum(recent[-6:-3])
        after = sum(recent[-3:])
        if before > 0 and after > 0:
            ratio = after / before
            mult *= 1.0 + ACCEL3_BONUS * min(2.0, max(0.0, math.log2(ratio)))
    return mult


def project(game):
    """Adjusted 30-day projection for one eligible game, or None."""
    visits = game.get("visits", 0)
    if visits >= ELIGIBLE_MAX:
        return None
    daily = game.get("daily_visits") or []
    age = game.get("days_since_release", 1) or 1
    if not daily:
        return None

    # Only days after release carry signal; leading zeros are pre-release.
    start = max(0, len(daily) - age)
    window = daily[start:]
    xs = list(range(len(window)))
    ys = [math.log(max(1, d)) for d in window]

    slope, intercept = theil_sen(xs, ys)
    n = len(window)

    if n <= 1:
        # A single day of history: no trend to measure, trust the launch
        # at a modest fixed climb, not at a spike's pace.
        slope = SLOPE_PRIOR_SHORT
        level = math.exp(ys[0]) if ys else 0.0
    else:
        prior = 0.085 if n <= 4 else SLOPE_PRIOR
        weight = n / (n + PRIOR_WEIGHT_DAYS)
        slope = weight * slope + (1.0 - weight) * prior
        cap = SLOPE_CAP_SHORT if n <= 4 else SLOPE_CAP
        slope = min(cap, max(0.0, slope))
        if n <= 2:
            # Two days cannot show a trend either; hold the climb to the
            # same modest rate as a single day.
            slope = SLOPE_PRIOR_SHORT
        # Refit the intercept at the final slope. The intercept Theil-Sen
        # returns belongs to the raw slope; pairing it with the shrunk and
        # clamped slope understates the level of fast growers.
        intercept = median([y - slope * x for x, y in zip(xs, ys)])
        level = math.exp(intercept + slope * (n - 1))

    if level <= 0:
        return None

    # Geometric sum of the next HORIZON days at the fitted daily growth.
    growth = math.exp(slope)
    future = level * sum(growth ** k for k in range(1, HORIZON + 1))
    adjusted = (visits + future) * quality_multiplier(game, n)
    return adjusted


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    limit = week_pick_count(platform_drift(games))
    if limit == 0:
        return []

    scored = []
    for g in games:
        value = project(g)
        if value is not None and value >= TARGET:
            scored.append((value, g["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:limit]]


def main():
    inputs = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".in"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in inputs:
        case_id = name[:-3]
        with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(OUTPUT_DIR, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
