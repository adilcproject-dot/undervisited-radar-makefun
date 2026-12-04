# Undervisited Radar — forecaster

Python 3.13, standard library only. Reads one snapshot from
`/input/<id>.in`, writes `{"ranked": [...]}` to `/output/<id>.out`.

## How it picks

1. **Week type.** From established games (≥ 25,000 visits): the median
   ratio of last-week over previous-week daily visits. Below 0.89 the week
   is dead → empty list. Below 0.985 it is quiet → 2 picks. Below 1.10 it
   is normal → 6 picks (8 when the drift is at least 1.015). At or above
   1.10 it is viral → 10 picks.
2. **Trend.** For each eligible game (< 25,000 visits) a robust Theil–Sen
   fit on log daily visits over its post-release window only. The level is
   read off the fitted line on the last day (intercept refit at the final
   slope). The slope is shrunk toward a 0.05/day prior and clamped to
   [0, 0.12]; histories of ≤ 4 days get tighter caps (0.075–0.10) and ≤ 2
   days use a fixed 0.06/day slope.
3. **Projection.** Geometric 30-day projection from the fitted level plus
   current visits, scaled by quality signals: favorites share (steeper
   curve for short histories), average session length above 8 minutes,
   young age, and recent acceleration (last 3 days vs the 3 before).
4. **Cut.** Only games whose adjusted projection reaches 100,000 visits
   are kept, ranked best first.

Deterministic: no randomness, no clock, no network. Runs in well under
the 2-second cap per case.
