# Undervisited Radar — Forecaster

Python 3.13, standard library only. Reads one snapshot from `/input/<id>.in`
and writes `{"ranked": [...]}` to `/output/<id>.out`.

## How it picks

1. **Eligibility.** Only games with fewer than 25,000 total visits can break out.
2. **Trend.** For each eligible game, a robust Theil–Sen line is fitted to the
   log of its daily visits over its post-release window (pre-release zeros are
   skipped). The fitted level at the last day is projected 30 days forward
   geometrically, then current visits are added.
3. **Slope discipline.** The fitted slope is shrunk toward a prior
   (0.05/day, 0.085/day for histories of 3–4 days) with weight `n / (n + 4)`,
   then clamped to [0, 0.12] (0.075 for short histories). Histories of 2 days
   or fewer get no trend at all: they are projected at a fixed modest
   0.06/day, because a single big day is usually a spike that fades. The
   intercept is refitted at the final slope, so the level at the last day
   matches the climb actually projected.
4. **Quality.** The projection is scaled by favorite share (centered at 5.5%),
   a small bonus for sessions over 8 minutes, and a youth bonus (up to 1.12
   for games 3 days old or younger). For histories of 4 days or fewer the
   favorites curve is much steeper (slope 6.0, clamped to 0.70–1.60),
   because with no trend to read, the favorite share is the main evidence
   that a new launch has staying power. A recent-acceleration bonus
   (up to +70%) rewards games whose last 3 days beat the 3 before them;
   a decaying one-day spike scores near 1 here, while a game still climbing
   scores well above 1.
5. **Candidates.** Only games whose adjusted projection reaches 100,000 are
   kept, best first.
6. **Week size.** The week's character is read from the established games
   (25,000+ visits): the median ratio of last-week to prior-week daily visits.
   Below 0.89 the week is dead and the answer is `[]`; below 0.99 it is quiet
   (2 picks); below 1.12 it is normal (6 picks, 8 when drift ≥ 1.015); at or
   above 1.12 it is viral (10 picks).

Deterministic: no randomness, no time or dict-order dependence; identical
input bytes give identical output bytes. Runs in well under 2 seconds per
snapshot.
