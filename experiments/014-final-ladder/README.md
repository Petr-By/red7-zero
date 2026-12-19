# 014-final-ladder
Date: 2026-10-15   Code: 7697b57   (step 5 of experiments/010-diagnose/PLAN.md)

## Setup
One round-robin of every net from the overnight queue next to the anchors: Random, Greedy, honest UCT `fair:200:5:value`, nets played as `az-honest:<ckpt>:200:4`. 120 seat-balanced complete games per pair, `scripts/gauntlet.py` then `scripts/rating.py --anchor random --boot` (job 030, 2,649 s). Raw: gauntlet.json / gauntlet.md; ratings: gauntlet_ratings.md / .json.

## Result (rating, Random = 0, 95% bootstrap interval)
| player | rating | note |
|---|---|---|
| fair:200:5:value (honest tree search) | +376 [+349, +401] | anchor |
| exp 008 seed 0, iteration 200 (40,000 games) | +373 [+348, +404] | long run |
| exp 008 seed 0, iteration 300 (60,000 games) | +368 [+342, +398] | long run |
| exp 008 seed 0, iteration 100 (20,000 games) | +337 [+312, +362] | long run |
| value lambda 0.25, iteration 60 | +332 [+309, +362] | exp 013 |
| exp 008 seed 0, iteration 60 (baseline) | +299 [+273, +329] | |
| exp 006 seed 1, iteration 60 (baseline, other seed) | +294 [+269, +320] | |
| net 384x8, iteration 60 | +286 [+264, +316] | exp 013 |
| 800 gradient steps, iteration 60 | +265 [+239, +294] | exp 013 |
| cosine LR 1e-3 -> 1e-4, iteration 60 | +259 [+232, +286] | exp 013 |
| value lambda 0.75, iteration 60 | +233 [+204, +258] | exp 013 |
| Greedy | +99 [+76, +120] | |
| Random | 0 | |

Head to head (row beats column, 120 games): iteration 200 beats tree search 52%, iteration 300 beats tree search 43%, iteration 200 beats iteration 300 52%, iteration 300 beats iteration 100 57%, iteration 100 beats iteration 60 52%.

## Conclusion
Ratings are comparable only inside this ladder (the same tree search was +355 in exp 009, +396 in exp 011). Two baseline seeds at iteration 60 agree (+299, +294), so run-to-run noise at this size is small next to the effects below. See experiments/015-long-run and 013-ablations for the readings.
