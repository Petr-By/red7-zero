# 019-ladder3 - strong search: second seed, stacked with lambda 0.25, and honest tree search at 800 sims
Date: 2026-10-15   Code: 08a9a7f   (jobs 041, 042, 043; training in experiments/017-strong-search)

## Hypotheses
(1) The +426 of exp 018 is not a lucky seed. (2) Strong search and value lambda 0.25 stack. (3) Where does the net stand against honest tree search at 800 simulations, a harder yardstick than the 200-sim one?

## Setup
Three 60-iteration runs (12,000 games each), 800 sims K=2, 200 games per iteration, 400 gradient steps: seed 0 lambda 0.5 (exp 017, s800k2), seed 1 lambda 0.5 (s800k2_seed1, 92 min), seed 0 lambda 0.25 (s800k2_lam025, 93 min). Ladder: 120 games per pair, nets played as `az-honest:<ckpt>:200:4`, tree search `fair:200:5:value` and `fair:800:5:value`, plus references (`scripts/gauntlet.py` + `scripts/rating.py`, 936 s).

## Result (rating, Random = 0, 95% bootstrap interval)
| player | rating |
|---|---|
| honest tree search, 800 sims | +465 [+435, +500] |
| strong search + lambda 0.25, seed 0, iteration 60 | +451 [+421, +481] |
| strong search, seed 1, iteration 60 | +402 [+371, +433] |
| strong search, seed 0, iteration 60 | +390 [+358, +419] |
| honest tree search, 200 sims | +366 [+332, +397] |
| old setup, 40,000 games (exp 008 seed 0 iteration 200) | +364 [+335, +395] |
| lambda 0.25 with 200-sim search, seed 0, iteration 60 | +327 [+296, +360] |
| old setup, 12,000 games (iteration 60) | +297 [+267, +327] |
| Greedy | +76 |
| Random | 0 |
Head to head against tree search at 800 sims (net's win rate, 120 games): stacked net 51%, seed 1 net 42%, seed 0 net 39%.
Training evals at iterations 40-60 (vs Random / vs Greedy): seed 1 about 93% / 89% at iteration 60, stacked 96% / 91% at iteration 60 (single evals of 100 games).

## Conclusion
(1) Holds: seed 1 (+402) agrees with seed 0 (+390 here), both about 100 points above the 12k-game old-setup net (+297) and 25-35 above 200-sim tree search. (2) Plausible, single seed: strong search + lambda 0.25 reaches +451, about 55 above the mean of the two lambda-0.5 seeds, and wins 51% against 800-sim tree search; the interval of this net overlaps those of the other two (+421..+481 vs +358..+433), so it is a candidate stack, not a proven one. (3) Honest tree search at 800 sims is the new bar: +465, and the lambda-0.5 nets are still ~65-75 below it (39-42% head to head); only the stacked net is level with it.
Caveat on precision: the seed-0 strong-search net was +426 in the exp 018 ladder and +390 here, a 36-point swing between rosters although the net is the same; the quoted +-30 intervals understate the ladder-to-ladder variation, so differences below ~40 points between nets rated in different ladders (and, to be safe, within one ladder) should not be read as real. Use the head-to-head table (gauntlet.md) next to the ratings.
