#!/usr/bin/env python3
"""Undervisited Radar - Attempt 8 (core: Attempt 7 framework).

Forecaster: Theil-Sen fit on log daily visits (post-release window only),
level from the fitted line at the last day with the intercept refit at the
final slope, slope shrunk toward a 0.05/day prior, 30-day geometric
projection plus current visits, quality multiplier, and week-kind gating
from the drift of established games. See README.md for the locked rules.
"""

import json
import math
import os
import sys
from statistics import median

TARGET = 100000
ELIGIBLE_MAX = 25000
DRIFT_DEAD = 0.89
DRIFT_QUIET = 0.985
DRIFT_NORMAL = 1.10
DRIFT_VIRAL_BOOST = 1.015
PRIOR_SLOPE = 0.05
SLOPE_MAX = 0.12
SESS_BONUS_MIN = 8.0
SESS_BONUS = 0.05


def _as_int(value, default=None):
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return default


def _as_number(value, default=None):
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return default


def validate_snapshot(data):
    """Drop malformed records, clamp fields to sane ranges."""
    if not isinstance(data, dict):
        return []
    games = data.get("games")
    if not isinstance(games, list):
        return []
    out = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid.startswith("g"):
            continue
        visits = _as_int(g.get("visits"))
        favorites = _as_int(g.get("favorites"))
        session = _as_number(g.get("avg_session_min"))
        age = _as_int(g.get("days_since_release"))
        daily = g.get("daily_visits")
        if visits is None or favorites is None or session is None or age is None:
            continue
        if not isinstance(daily, list) or not daily:
            continue
        vals = []
        ok = True
        for v in daily:
            iv = _as_int(v)
            if iv is None:
                ok = False
                break
            vals.append(max(0, iv))
        if not ok:
            continue
        out.append({
            "id": gid,
            "visits": max(0, visits),
            "favorites": min(max(0, favorites), max(0, visits)),
            "session": max(0.0, min(session, 120.0)),
            "age": max(1, age),
            "daily": vals,
        })
    return out


def _theil_sen(xs, ys):
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if dx:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return 0.0
    return median(slopes)


def _accel3(daily):
    """Mean of last 3 days over mean of prior 3 days; 1.0 when undefined."""
    if len(daily) < 6:
        return 1.0
    recent = daily[-3:]
    prior = daily[-6:-3]
    pm = sum(prior) / len(prior)
    if pm <= 0:
        return 1.0
    return (sum(recent) / len(recent)) / pm


def revival_boost(age, accel):
    """Moderate multiplier for an old game showing fresh acceleration.

    A game older than 14 days is normally projected from its long, flat
    history, which buries a genuine revival. When its last-3-days
    acceleration clears the revival bar, the base projection is scaled up
    instead of being replaced: a short-window projection on its own
    explodes geometrically and floods the list with false positives.
    """
    if age > 14 and accel >= 1.5:
        return 1.5
    return 1.0


def forecast(g):
    """Adjusted 30-day projection for one validated game, or None."""
    if g["visits"] >= ELIGIBLE_MAX:
        return None
    daily = g["daily"]
    age = g["age"]
    n = len(daily)
    win = daily[max(0, n - age):] if age < n else daily
    if not win:
        return None
    m = len(win)
    last = win[-1]
    if m <= 4:
        # Short history: level is the last day only, flat 30-day projection.
        proj = g["visits"] + 30.0 * last
    else:
        xs = list(range(m))
        ys = [math.log(max(v, 1)) for v in win]
        ts = _theil_sen(xs, ys)
        slope = (m * ts + 3.0 * PRIOR_SLOPE) / (m + 3.0)
        slope = max(0.0, min(slope, SLOPE_MAX))
        intercept = median([y - slope * x for x, y in zip(xs, ys)])
        level = math.exp(intercept + slope * (m - 1))
        if slope > 1e-9:
            growth = (1.0 + slope) * ((1.0 + slope) ** 30 - 1.0) / slope
        else:
            growth = 30.0
        proj = g["visits"] + level * growth
    # Quality multiplier: favorites share, session length, young age,
    # and short-term acceleration.
    fav = g["favorites"] / max(g["visits"], 1)
    k = 8.0 if age <= 4 else 5.0
    mult = 1.0 + min(k * fav, 0.6)
    if g["session"] > SESS_BONUS_MIN:
        mult *= 1.0 + SESS_BONUS
    if age <= 4:
        mult *= 1.10
    accel = _accel3(win)
    if accel > 1.0:
        mult *= 1.0 + min(0.15 * (accel - 1.0), 0.30)
    adj = proj * mult
    adj *= revival_boost(age, accel)
    if adj < TARGET:
        return None
    return adj


def week_drift(games):
    """Median last-week / prior-week ratio over established games."""
    ratios = []
    for g in games:
        if g["visits"] < ELIGIBLE_MAX:
            continue
        daily = g["daily"]
        if len(daily) < 14:
            continue
        recent = daily[-7:]
        prior = daily[-14:-7]
        pm = sum(prior) / 7.0
        if pm <= 0:
            continue
        ratios.append((sum(recent) / 7.0) / pm)
    if not ratios:
        return 1.0
    return median(ratios)


def pick_count(drift):
    if drift < DRIFT_DEAD:
        return 0
    if drift < DRIFT_QUIET:
        return 2
    if drift < DRIFT_NORMAL:
        return 8 if drift >= DRIFT_VIRAL_BOOST else 6
    return 10


def fake_spike(g, med_session, drift):
    """True for a non-viral candidate that spikes hard on shallow sessions.

    A sharp one-day spike with a session length far below the snapshot
    median is usually a flash in the pan, not a breakout. The filter only
    applies outside viral weeks: in a viral week even spiky, short-session
    games break out for real, so they must not be thrown away.
    """
    if drift >= DRIFT_NORMAL:
        return False
    daily = g["daily"]
    age = g["age"]
    n = len(daily)
    win = daily[max(0, n - age):] if age < n else daily
    if not win:
        return False
    mean = sum(win) / len(win)
    if mean <= 0:
        return False
    spike = max(win) / mean
    return spike >= 1.5 and g["session"] < 0.8 * med_session


def rank_snapshot(data):
    games = validate_snapshot(data)
    drift = week_drift(games)
    limit = pick_count(drift)
    if limit == 0:
        return []
    med_session = median([g["session"] for g in games]) if games else 0.0
    scored = []
    for g in games:
        if fake_spike(g, med_session, drift):
            continue
        adj = forecast(g)
        if adj is not None:
            scored.append((g["id"], adj))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [gid for gid, _ in scored[:limit]]


def _resolve_paths(argv):
    if len(argv) >= 3:
        return argv[1], argv[2]
    in_dir = "/input"
    out_dir = "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no input file in /input")
    name = names[0]
    return os.path.join(in_dir, name), os.path.join(out_dir, name[:-3] + ".out")


def main(argv):
    in_path, out_path = _resolve_paths(argv)
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ranked = rank_snapshot(data)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
