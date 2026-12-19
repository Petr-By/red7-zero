# 047-warmstart-drift
Date: 2026-10-27   Code: 86dd672

## Hypothesis
Continuing training from iteration 360 (exp 044 control arm C) loses strength gradually from the first iterations, measured at 200-sim search against 360 along the run's checkpoints

## Setup
Job 089: iteration 360 vs checkpoints 0, 10, 30, 60, 100, 150, 200 of exp 044's control arm C (warm start from 360,
current rules, exp 029 recipe: 800 sims, K=2, lambda 0.25, lr 1e-3 constant, 200 games per iteration), both with
200-sim search K=4 (neutral give-up prior), 200 games per checkpoint, seats alternate. 1,027 s.

## Result
| C iteration (games) | C wins vs 360 (Wilson 95%) |
|---|---|
| 0 (= 360's weights) | 50.0% [43.1, 56.9] |
| 10 (2k) | 48.0% [41.2, 54.9] |
| 30 (6k) | 47.5% [40.7, 54.4] |
| 60 (12k) | 44.5% [37.8, 51.4] |
| 100 (20k) | 44.0% [37.3, 50.9] |
| 150 (30k) | 38.5% [32.0, 45.4] |
| 200 (40k) | 41.0% [34.4, 47.9] |

## Conclusion
Supported: the drift is gradual, about -1 point of win rate per 2-3k games, from the first iterations, significant by
iteration 150. Not a one-off shock (e.g. a fresh buffer) but steady movement away from 360 under the same recipe that
produced it; consistent with 360 being a lucky point of a noisy constant-LR run (selection). Next: lower learning rate
for fine-tuning, or several checkpoints picked by a ladder. L-067.
