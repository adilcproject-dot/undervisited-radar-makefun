"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from each
<input-id>.in file in INPUT_DIR (default /input) and writes
{"ranked": [...]} to the matching <id>.out in OUTPUT_DIR (default /output).

Method (fitted on the 12 public practice snapshots):
- Robust growth: a Theil-Sen fit of log daily visits resists the one-day
  spikes that fade within days, which dominate naive last-day rankings.
  The fitted slope is shrunk toward a 0.05/day prior (new launches with
  <= 4 nonzero days get the prior outright, their measured slope is noise)
  and capped at 0.12/day, because very steep measured slopes almost never
  persist.
- Projection: the trend level is extrapolated at the shrunk slope for 30
  days; a game is scored by (visits + projected next-30-days visits),
  boosted when its favorites/visits share is above 0.04 and a little
  more when its average session runs long (both are noisy signals of
  staying power).
- Week kind: the platform-wide drift (log slope of total daily visits)
  and the median per-game second-half/first-half ratio tell a week where
  nothing breaks out (empty list) from quiet (2 picks), normal (6 picks)
  and viral (10 picks) weeks. Extra picks past the number of breakouts
  dilute the DCG score, so quiet weeks stay selective.
Deterministic: no randomness, no clock, no I/O outside the input/output
dirs. Pure standard library.
"""

import json
import math
import os
import statistics

INPUT_DIR = os.environ.get("INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/output")

TARGET = 100000          # breakout threshold on visits + next 30 days
ELIGIBLE_MAX = 25000     # only games below this may be ranked
HORIZON = 30             # days to project forward
PRIOR_SLOPE = 0.05       # prior daily log-growth rate
SHRINK_K = 6.0           # pseudo-count pulling measured slopes to the prior
SLOPE_CAP = 0.12         # steepest daily log-growth we trust
FAV_BONUS = 6.0          # weight on favorites/visits share above 0.04
SESS_BONUS = 0.05        # weight on average session length above 8 min.
# Session length is the second staying-power signal the brief names:
# breakouts average ~17 min vs ~14 min for other eligible games, so a
# long session lifts a game's score a little. Kept small (5% per 4 min
# above 8) because the signal is noisy and must not override growth.
EMPTY_TSLOPE = 0.010     # platform log-drift below this -> empty week
EMPTY_TSLOPE_SOFT = 0.016
EMPTY_MEDR = 0.92        # ...together with a low median game ratio
QUIET_MEDR = 1.02        # median game ratio below this -> quiet week.
# A week whose median game barely grows (ratio ~1.01) has few
# breakouts; giving it a normal week's 6 picks mostly adds wrong picks
# that dilute the DCG score, so it is gated as quiet (2 picks).
NORMAL_MEDR = 1.10       # ...below this -> normal week, else viral
N_QUIET = 2
N_NORMAL = 5             # normal weeks hold 4-8 breakouts; the 6th pick
# almost never clears the bar and only dilutes the score, so stop at 5.
N_VIRAL = 10


def theil_sen(daily):
    """Robust log-linear fit of daily visits.

    Returns (slope, trend level at the last day, number of nonzero days).
    The median pairwise slope ignores one-day spikes; the level is the
    fitted value at the final day, so spikes do not inflate it either.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if not pts:
        return 0.0, 1.0, 0
    if len(pts) == 1:
        return 0.0, float(pts[0][1] and math.exp(pts[0][1])), 1
    slopes = []
    for a in range(len(pts)):
        xa, ya = pts[a]
        for b in range(a + 1, len(pts)):
            xb, yb = pts[b]
            slopes.append((yb - ya) / (xb - xa))
    slope = statistics.median(slopes)
    inter = statistics.median([y - slope * x for x, y in pts])
    level = math.exp(inter + slope * (len(daily) - 1))
    return slope, level, len(pts)


def week_stats(games):
    """Platform drift and median game growth ratio for one snapshot.

    tslope: OLS slope of log total daily visits across all games.
    medr: median over games (first-half mean > 50) of the ratio of the
    second-half mean daily visits to the first-half mean.
    Empty weeks drift near zero or down; viral weeks drift up strongly
    and most games grow; quiet weeks sit in between.
    """
    if not games:
        return 0.0, 0.0
    n = len(games[0]["daily_visits"])
    totals = [0] * n
    for g in games:
        dv = g["daily_visits"]
        for d in range(min(n, len(dv))):
            totals[d] += dv[d]
    xs = list(range(n))
    ys = [math.log(t) if t > 0 else 0.0 for t in totals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    tslope = 0.0
    if den:
        tslope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ratios = []
    for g in games:
        dv = g["daily_visits"]
        h = len(dv) // 2
        if h == 0 or len(dv) - h == 0:
            continue
        first = sum(dv[:h]) / h
        last = sum(dv[h:]) / (len(dv) - h)
        if first > 50:
            ratios.append(last / first)
    medr = statistics.median(ratios) if ratios else 0.0
    return tslope, medr


def game_value(g):
    """Predicted visits after 30 days, quality-adjusted."""
    dv = g["daily_visits"]
    slope, level, nz = theil_sen(dv)
    if nz <= 4:
        # A launch's first few days say almost nothing about its
        # sustained growth rate; use the prior instead of the noise.
        slope = PRIOR_SLOPE
    else:
        slope = (nz * slope + SHRINK_K * PRIOR_SLOPE) / (nz + SHRINK_K)
    if slope > SLOPE_CAP:
        slope = SLOPE_CAP
    if slope > 0.005:
        proj = level * math.exp(slope) * (math.exp(HORIZON * slope) - 1) \
            / (math.exp(slope) - 1)
    else:
        proj = level * HORIZON
    visits = g["visits"]
    favr = (g["favorites"] / visits) if visits else 0.0
    quality = 1.0 + FAV_BONUS * max(0.0, favr - 0.04)
    quality *= 1.0 + SESS_BONUS * max(0.0, g["avg_session_min"] - 8.0) / 4.0
    return (visits + proj) * quality


def rank(snapshot):
    games = snapshot.get("games", [])
    if not games:
        return []
    tslope, medr = week_stats(games)
    if tslope < EMPTY_TSLOPE or (tslope < EMPTY_TSLOPE_SOFT and medr < EMPTY_MEDR):
        return []  # a week where nothing breaks out: any pick scores 0
    if medr < QUIET_MEDR:
        limit = N_QUIET
    elif medr < NORMAL_MEDR:
        limit = N_NORMAL
    else:
        limit = N_VIRAL
    scored = []
    for g in games:
        if g["visits"] < ELIGIBLE_MAX:
            scored.append((game_value(g), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:limit]]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names = sorted(n for n in os.listdir(INPUT_DIR) if n.endswith(".in"))
    for name in names:
        stem = name[:-3]
        out_path = os.path.join(OUTPUT_DIR, stem + ".out")
        try:
            with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as f:
                snapshot = json.load(f)
            ranked = rank(snapshot)
        except Exception:
            ranked = []
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"ranked": ranked}, f)
            f.write("\n")


if __name__ == "__main__":
    main()
