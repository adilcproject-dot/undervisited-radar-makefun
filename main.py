#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in (or from a path given on the
command line) and writes {"ranked": [...]} to /output/<id>.out.

Method, in brief: for every eligible game (visits < 25,000) fit a robust
Theil-Sen line to log daily visits over its post-release window, shrink
the slope toward a 0.05/day prior, project the fitted level geometrically
30 days out, scale by a quality multiplier (favorites share, session
length, young age, recent acceleration), and keep the games whose
adjusted projection reaches 100,000. How many to list depends on the
week's drift, read off the established games' last-week / prior-week
visit ratio: dead -> none, quiet -> 2, normal -> 6 (8 on a rising
drift), viral -> 10.

Two guards sit around that core. The snapshot is validated first:
malformed game records are dropped and the surviving fields are
clamped into range, so one bad record never voids the answer. And
games with four or fewer post-release days skip the trend fit
entirely: their level is the window mean grown at the prior rate,
because a slope fitted to so few points is mostly noise.

Standard library only, deterministic, no network.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX = 25_000
TARGET = 100_000
HORIZON_DAYS = 30
PRIOR_SLOPE = 0.05
SLOPE_MAX = 0.12
SHORT_SLOPE_MAX = 0.09
SHORT_HISTORY = 4


def post_release_window(game):
    """Daily visits after release: pre-release days are zeroes at the front."""
    daily = game.get("daily_visits") or []
    rel = game.get("days_since_release") or 0
    take = min(len(daily), max(int(rel), 1))
    return list(daily[-take:]) if take else []


def fit_log_trend(window):
    """Theil-Sen slope on log daily visits; level = fitted value at last day."""
    pts = [(i, math.log(v)) for i, v in enumerate(window) if v > 0]
    if len(pts) < 2:
        return 0.0, float(window[-1]) if window else 0.0
    slopes = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            (ia, ya), (ib, yb) = pts[a], pts[b]
            slopes.append((yb - ya) / (ib - ia))
    slope = statistics.median(slopes)
    intercept = statistics.median([y - slope * i for i, y in pts])
    level = math.exp(intercept + slope * (len(window) - 1))
    return slope, level


def shrink_slope(slope, n):
    """Pull the raw slope toward the prior; short histories get a low cap."""
    w = n / (n + 4.0)
    s = PRIOR_SLOPE + (slope - PRIOR_SLOPE) * w
    cap = SHORT_SLOPE_MAX if n <= SHORT_HISTORY else SLOPE_MAX
    return min(max(s, 0.0), cap)


def project_total(visits, level, slope):
    """Current visits plus 30 days of geometric growth from the fitted level."""
    if level <= 0:
        return float(visits)
    r = math.exp(slope)
    if r <= 1.0:
        future = level * HORIZON_DAYS
    else:
        future = level * r * (r ** HORIZON_DAYS - 1.0) / (r - 1.0)
    return visits + future


def quality_multiplier(game, window):
    """Staying-power scaling: favorites share, session length, age, accel."""
    visits = max(game.get("visits") or 0, 1)
    fav_rate = (game.get("favorites") or 0) / visits
    fav = 0.80 + min(fav_rate, 0.15) * 4.0
    sess = game.get("avg_session_min") or 0.0
    sess_m = 1.0 + 0.12 * min(max(sess - 8.0, 0.0) / 4.0, 1.0)
    age = game.get("days_since_release") or 0
    if age <= 7:
        age_m = 1.12
    elif age <= 14:
        age_m = 1.08
    elif age <= 30:
        age_m = 1.04
    else:
        age_m = 1.0
    accel_m = 1.0
    if len(window) >= 6:
        recent = sum(window[-3:]) / 3.0
        prior = sum(window[-6:-3]) / 3.0
        if prior > 0:
            accel = recent / prior
            accel_m = min(max(1.0 + 0.15 * (accel - 1.0), 0.90), 1.18)
    return fav * sess_m * age_m * accel_m


def _as_int(value, default=0):
    """Best-effort int coercion; booleans and junk fall back to default."""
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_number(value, default=0.0):
    """Best-effort float coercion; booleans and junk fall back to default."""
    if isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def validate_snapshot(snap):
    """Clean the snapshot into the games the forecaster may rank.

    Drops records that are not objects, lack a usable id or daily
    series, or carry impossible counts; clamps the rest into range
    (favorites never above visits, no negative counts, sessions never
    negative, at least one day since release). A malformed snapshot
    yields an empty list instead of a crash, so one bad record can
    never take the whole answer down with it.
    """
    if not isinstance(snap, dict):
        return []
    games = snap.get("games")
    if not isinstance(games, list):
        return []
    clean = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        daily = g.get("daily_visits")
        if not isinstance(daily, list) or not daily:
            continue
        series = [max(_as_int(v, 0), 0) for v in daily]
        visits = max(_as_int(g.get("visits"), 0), 0)
        favorites = min(max(_as_int(g.get("favorites"), 0), 0), visits)
        clean.append({
            "id": gid,
            "visits": visits,
            "favorites": favorites,
            "avg_session_min": max(_as_number(g.get("avg_session_min"), 0.0), 0.0),
            "days_since_release": max(_as_int(g.get("days_since_release"), 1), 1),
            "daily_visits": series,
        })
    return clean


def short_history_projection(game, window):
    """Adjusted projection for games with four or fewer post-release days.

    A trend fitted to so few points is mostly noise: a launch spike or
    a single quiet day would set the slope, and the fitted level would
    chase the last day. Instead take the window's mean as the level and
    grow it at the prior rate, letting the quality multiplier
    (favorites share, session length, young age, acceleration) do the
    ranking. Four days is the same boundary the slope cap already uses.
    """
    level = sum(window) / len(window)
    total = project_total(game.get("visits") or 0, level, PRIOR_SLOPE)
    return total * quality_multiplier(game, window)


def forecast(game):
    """Adjusted 30-day projection for one eligible game, or None."""
    window = post_release_window(game)
    if not window:
        return None
    if len(window) <= SHORT_HISTORY:
        return short_history_projection(game, window)
    slope_raw, level = fit_log_trend(window)
    slope = shrink_slope(slope_raw, len(window))
    total = project_total(game.get("visits") or 0, level, slope)
    return total * quality_multiplier(game, window)


def week_drift(games):
    """Median last-week / prior-week ratio over established games."""
    ratios = []
    for g in games:
        if (g.get("visits") or 0) >= ELIGIBLE_MAX:
            d = g.get("daily_visits") or []
            if len(d) >= 14:
                prev, last = sum(d[:7]), sum(d[7:])
                if prev > 0:
                    ratios.append(last / prev)
    return statistics.median(ratios) if ratios else None


def pick_limit(drift):
    """How many games to list for this kind of week."""
    if drift is None:
        return 6
    if drift < 0.89:
        return 0
    if drift < 0.985:
        return 2
    if drift < 1.10:
        return 8 if drift >= 1.015 else 6
    return 10


def rank_snapshot(snap):
    games = validate_snapshot(snap)
    limit = pick_limit(week_drift(games))
    if limit == 0:
        return []
    scored = []
    for g in games:
        try:
            if (g.get("visits") or 0) >= ELIGIBLE_MAX:
                continue
            adj = forecast(g)
            if adj is not None and adj >= TARGET:
                scored.append((adj, g.get("id")))
        except Exception:
            continue
    scored.sort(key=lambda t: (-t[0], t[1] or ""))
    return [gid for _, gid in scored[:limit] if gid]


def find_input(argv):
    if len(argv) > 1:
        src = argv[1]
        dst = argv[2] if len(argv) > 2 else None
        if dst is None:
            base = os.path.basename(src)
            if base.endswith(".in"):
                base = base[:-3]
            dst = os.path.join("/output", base + ".out")
        return src, dst
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    src = os.path.join("/input", names[0])
    return src, os.path.join("/output", names[0][:-3] + ".out")


def main(argv):
    try:
        src, dst = find_input(argv)
    except Exception:
        return 1
    try:
        with open(src, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
    except Exception:
        ranked = []
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
