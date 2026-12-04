# Undervisited Radar

Predicts which eligible Roblox games (under 25,000 visits) will pass
100,000 visits within 30 days, ranked likeliest first.

## How it works

- **Trend:** for each eligible game, a robust Theil–Sen fit on log daily
  visits over its post-release window. The slope is shrunk toward a
  0.05/day prior and clamped to [0, 0.12] (tighter, 0.09, for histories
  of 4 days or fewer); the level is the fitted value on the last day.
- **Projection:** the fitted level grows geometrically for 30 days and is
  added to current visits.
- **Quality:** the projection is scaled by favorites share, a bonus for
  average sessions over 8 minutes, a bonus for young games, and a bonus
  for recent acceleration (last 3 days vs the 3 before). Only adjusted
  projections of 100,000 or more are kept.
- **Week type:** the median last-week / prior-week visit ratio of
  established games sets how many picks to list — dead weeks list none,
  quiet weeks 2, normal weeks 6 (8 when the drift is at least 1.015),
  viral weeks 10.

## Running

`main.py` reads the snapshot from `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out` (paths may also be given as
arguments). Python 3.13 standard library only; deterministic; well
inside the 2-second cap per case.
