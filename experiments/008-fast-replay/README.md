# 008-fast-replay
Date: 2026-10-14   Code: 9899d75

## Hypothesis
The fast engine (exp 007) changes speed only: re-running exp 006 seed 0 with it (same config, same seed) should reproduce that curve within the confidence intervals (exp 006 seed 0 / seed 1: ~86% vs Random and ~74-75% vs Greedy over iterations 41-60; 80% vs Random at iteration 26, 70% vs Greedy at iteration 32), in about a sixth of the time.

## Setup
Identical to exp 006 seed 0 (200 sims, K=4, 200 games/iter, 400 grad steps, value target mix, buffer 200k, 60 iterations, eval every 2nd iteration with 100 games per opponent, seed 0) except `--engine fast` (default now), `--sp-batch 8`, and no `--max-seconds`.
Command: `caffeinate -i python scripts/train.py --out experiments/008-fast-replay/seed0 --iters 60 --games-per-iter 200 --grad-steps 400 --batch 256 --sims 200 --K 4 --eval-games 100 --eval-every 2 --save-every 5 --procs 8 --value-mode mix --value-lambda 0.5 --buffer 200000 --seed 0` (job 015). Estimated ~35 min.
Differences that remain: games are split into chunks across workers, so the replay buffer is filled in a different order and gradient batches differ; float rounding in the batched numpy forward. So the curve should match statistically, not bit for bit.

## Result
All 60 iterations (12,000 games) finished in 37.0 minutes (2,217 s) versus 3.58 h for exp 006 seed 0: 5.8x faster. Blocks pool the evaluations (about 500 games per cell), 95% Wilson CI; exp 006 seed 0 in brackets for comparison.

| iterations | vs Random, exp 008 (fast) | vs Random, exp 006 seed 0 | vs Greedy, exp 008 (fast) | vs Greedy, exp 006 seed 0 |
|---|---|---|---|---|
| 0 (untrained) | 49% [39,59] | 49% [39,59] | 46% [37,56] | 46% [37,56] |
| 1-10 | 71% [67,75] | 70% [66,74] | 55% [51,60] | 56% [52,60] |
| 11-20 | 75% [71,79] | 74% [70,77] | 60% [56,64] | 63% [59,67] |
| 21-30 | 79% [76,83] | 81% [78,85] | 67% [63,71] | 66% [62,70] |
| 31-40 | 83% [79,86] | 82% [78,85] | 72% [68,76] | 71% [66,74] |
| 41-50 | 85% [81,87] | 86% [82,88] | 75% [71,78] | 73% [69,77] |
| 51-60 | 86% [83,89] | 85% [82,88] | 76% [72,80] | 75% [71,79] |

The untrained baseline is identical (same net, same seeds). Final evaluation at iteration 60 (100 games each): 81% [72,87] vs Random, 78% [69,85] vs Greedy (single evaluations; the block rows are the better estimate). Per iteration: self-play ~20-23 s, evaluation ~14-17 s every second iteration.

## Conclusion
Supported. The fast engine reproduces the exp 006 learning curve within the confidence intervals in every block (largest difference 3 points, always inside the overlapping CIs) while cutting wall-clock from 3.58 h to 37 min. Speed-ups of exp 007 can be used for all further runs. Caveat: a single seed was replayed, so this shows the curves agree, not that they are identical run to run.
