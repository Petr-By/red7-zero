# 055-gumbel-root-h2h
Date: 2026-11-20   Code: no-git

## Hypothesis
With the SAME network (360) and budget (1,600 simulations over 4 deals), the Gumbel root (sequential halving on values) wins more games than the current search (choice by visit counts): pooled over 4,000 games the 95% interval lies above 50%

## Setup
Why: exp 054 (decision benchmark, L-078): Gumbel root +0.00080 [+0.00038, +0.00122] win value per decision and 3
instead of 12 misses in 93 exactly known positions, same network and budget; exp 049 gave 52.7% [49.6, 55.8] over
1,000 games (seed 0). Rule set before the run: pool the 1,000 games of exp 049 (search_only_1000.json) with 3,000 new
games (seed 1, other deals); confirmed if the pooled Wilson 95% interval lies above 50%, otherwise not confirmed.
Job 101 (Mac, ~3.2 h): scripts/h2h.py --a azg-search:<360>:1600:4 --b az-search:<360>:1600:4 --games 3000 --seed 1.
Known weakness to analyse separately: the Gumbel root is worse in the canvas step on the benchmark (L-078).

## Result
Job 101 (seed 1) was cut by a Mac restart after 45 of 60 chunks (unrelated to the result): 1,207 of 2,250 games
(h2h_seed1_partial_2250.log). Job 102 (seed 2, new deals, 2,846 s): 395 of 750 (h2h_750_seed2.json).
| games | Gumbel root wins | Wilson 95% | Elo |
|---|---|---|---|
| exp 049, seed 0 | 527 / 1,000 = 52.7% | [49.6, 55.8] | +19 |
| new, seeds 1 and 2 | 1,602 / 3,000 = 53.4% | [51.6, 55.2] | +24 [+11, +36] |
| **pooled** | **2,129 / 4,000 = 53.2%** | **[51.7, 54.8]** | **+22 [+12, +33]** |
The three batches agree (52.7 / 53.6 / 52.7%).

## Conclusion
Confirmed by the rule set before the run: with the same network (360) and the same 1,600 simulations over 4 deals,
choosing the root move by sequential halving on values (Gumbel root) wins 53.2% [51.7, 54.8] against the choice by
visit counts, +22 Elo [+12, +33]. First confirmed strength gain since iteration 360, and it needs no training. The
decision benchmark (exp 054) predicted the sign; its per-game conversion (+7.9 points) was about 2.5 times too high
(L-079). Known weakness left: unneeded canvas discards when already winning (exp 054 analysis/a2_canvas.txt). L-081.

