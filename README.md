# Undervisited Radar

A forecaster for the make.fun bounty **"Undervisited Radar: Rank the Next
Roblox Breakout"**. Given one snapshot of Roblox games, it ranks the small
games (under 25,000 total visits) most likely to pass 100,000 visits within
the next 30 days, and writes the ranking to `/output`.

## How to run it

```sh
python3 main.py
```

It scans `/input` for snapshot files (`*.in`), reads each one, and writes the
answer for it to `/output` with the same id and a `.out` extension. The
answer is JSON: `{"ranked": ["g123", "g45", ...]}`, at most ten ids, likeliest
first; an empty list means the week looks dead. It needs only the Python
standard library, runs in well under a tenth of a second per snapshot, and
is fully deterministic — the same snapshot always produces the same bytes.

## How it forecasts

1. **Growth on the log scale.** For every game, daily visits are turned into
   `log(1 + visits)` and a straight line is fitted with the Theil-Sen
   estimator (the median of all pairwise slopes), using only the days since
   the game was released. The fitted value on the last day is the game's
   current level, which keeps a one-day spike that fades from hijacking the
   forecast.
2. **Shrinkage.** A slope read off four or fewer days is capped, because a
   handful of points cannot support a steep daily rate. The slope is then
   pulled towards a 5%-a-day prior — the more history a game has, the more
   its own slope counts — and clipped to between 0% and 12% a day.
3. **Projection.** The game is projected 30 days forward from its fitted
   level at that rate and the result is added to its current total visits.
4. **Quality.** The projection is multiplied by a factor that rewards games
   whose visits turn into favorites, games with longer average sessions,
   and fresh launches that already draw a crowd. Only games whose adjusted
   projection reaches 100,000 are kept.
5. **Week type.** The platform's direction is read off the established
   games (25,000 visits or more): the median ratio of their visits in the
   last week to the week before. A falling platform means a dead week
   (empty answer) or a quiet week (two picks); a flat one means a normal
   week (six picks, eight when the platform is clearly rising); a rising
   platform means a viral week (ten picks).

## How it was calibrated

All constants were tuned on the kit's twelve public practice snapshots
(three quiet, three normal, three viral, three dead weeks) plus the worked
example. On those thirteen cases it scores **9.56 DCG in total and passes
every case** (example 1.00; practice cases between 0.46 and 1.00, bar 0.40).

## Files

- `main.py` — the whole program.
- `LICENSE` — MIT.
- `.makefun/owner.json` — the claim file naming the entry's payout wallet.
