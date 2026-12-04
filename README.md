# Undervisited Radar: Rank the Next Roblox Breakout

A Python forecaster (stdlib only) for the make.fun bounty. It reads one
snapshot of Roblox game records from `/input/<id>.in` and writes a ranked
list of at most 10 game ids to `/output/<id>.out`: the eligible games
(under 25,000 total visits) predicted to pass 100,000 visits within the
30 days after the snapshot, likeliest first.

## How it works

- **Growth fit:** for each eligible game, a robust Theil–Sen line is
  fitted to the log of its post-release daily visits. The slope is
  shrunk toward a prior of 0.05/day and clamped to [0, 0.12]; the level
  is refitted at the final slope. The 30-day projection is geometric
  from that level, plus current visits.
- **Quality signals:** the projection is scaled by favorites share,
  a session-length bonus (average session over 8 minutes), a young-age
  bonus, and a recent-acceleration bonus (last 3 days vs prior 3 days).
- **Short history:** games with at most 4 days of history get a
  dedicated estimator — launch days are inflated and a trend over
  1–4 points is noise, so the level is the most recent day alone,
  projected flat for 30 days with no assumed growth.
- **Input validation:** malformed records are dropped and out-of-range
  fields are clamped (favorites never exceeds visits, no negative
  counts, age at least 1); a malformed snapshot yields an empty list
  instead of a crash.
- **Week kind:** the number of picks follows the platform-wide drift
  (median last-week / prior-week ratio over established games):
  below 0.89 → empty list, 0.89–0.985 → 2 picks, 0.985–1.10 → 6 picks
  (8 when drift ≥ 1.015), 1.10 and up → 10 picks.

## Practice results

13/13 public examples pass (checker bar 0.4, ex1 bar 1.0), total DCG
9.358. Deterministic (two runs byte-identical); worst case 0.069 s
per snapshot against the 2 s cap.
