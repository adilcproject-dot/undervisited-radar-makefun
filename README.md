# Undervisited Radar — Attempt 8

Python 3.13 entry for the make.fun bounty
"Undervisited Radar: Rank the Next Roblox Breakout".
Reads one snapshot from `/input/<id>.in`, writes the ranked picks to
`/output/<id>.out` as `{"ranked": [...]}` (at most 10 eligible game ids).
For local testing it also accepts explicit paths:
`python3 main.py <input> <output>`.

## How it forecasts

Core (Attempt 7 framework, rebuilt from scratch in this session):

- **Validation** (`validate_snapshot`): malformed records are dropped,
  numeric fields are clamped to sane ranges.
- **Projection** (`forecast`): a Theil–Sen fit on the log of daily visits
  over the post-release window only. The level comes from the fitted line
  at the last day, with the intercept refit at the final slope. The slope
  is shrunk toward a 0.05/day prior and clamped to [0, 0.12]. The 30-day
  geometric projection is added to the game's current visits.
- **Short history** (age ≤ 4 days): the level is the last day only, with a
  flat 30-day projection — a young launch's few days cannot support a
  geometric slope.
- **Quality multiplier**: favorites share (steeper for age ≤ 4), a session
  bonus above 8 minutes, a young-age bonus, and a short-term acceleration
  bonus (mean of the last 3 days over the prior 3). Only an adjusted
  projection of at least 100,000 is kept.
- **Week-kind gate** (`week_drift`): the median last-week / prior-week
  visit ratio over established games (≥ 25,000 visits) sets how many
  picks are made — dead (< 0.89) 0, quiet (0.89–0.985) 2, normal
  (0.985–1.10) 6, or 8 when drift ≥ 1.015, viral (≥ 1.10) 10. These gate
  thresholds are exactly Attempt 7's and were **not** retuned.

## Attempt 8 levers (locked 5 Dec 2026)

1. **Fake-spike filter, non-viral weeks only** (`fake_spike`): outside
   viral weeks (drift < 1.10), a candidate whose spike ratio
   (max day / mean of its post-release window) is ≥ 1.5 while its
   average session is under 0.8× the snapshot's median session is
   dropped. In a viral week the filter is off, so genuine high-volume
   breakouts are never thrown away.
2. **Old-game revival multiplier** (`revival_boost`): for a game older
   than 14 days whose 3-day acceleration is ≥ 1.5, the base projection
   is multiplied by 1.5. The base projection is kept — it is never
   replaced by a short-window projection, which explodes geometrically
   and floods the list with false positives.

Deliberately **not** used: recalibrating the quiet/normal week boundary
(no macro feature separates quiet from normal weeks; the in-sample gain
was pure overfitting) and any short-window replacement projection.

## Verified on the 13 practice snapshots (official kit checker)

| case | score | case | score |
|------|-------|------|-------|
| ex1  | 1.0000 | p07 | 0.5494 |
| p01  | 0.6131 | p08 | 0.7936 |
| p02  | 0.6131 | p09 | 0.5104 |
| p03  | 0.7654 | p10 | 1.0000 |
| p04  | 0.6238 | p11 | 1.0000 |
| p05  | 0.4935 | p12 | 1.0000 |
| p06  | 0.6005 | **total** | **9.5628** |

All 13 pass their bars (0.4; ex1 needs 1.0). Deterministic: two full
runs produce byte-identical outputs. Worst case runs in ~65 ms, far under
the 2-second cap. `main.py` is 274 lines, kept small for the
compressed-repo-size tie-breaker.
