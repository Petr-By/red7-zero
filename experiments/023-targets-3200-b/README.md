# 023-targets-3200-b - is the 3,200-sim gain real? second seed and iteration 120
Date: 2026-10-16   Code: 037d18e   (jobs 053 continue seed 0 to iteration 120, 054 seed 1, 055 ladder; training files in experiments/022-targets-3200/s3200k2_lam025 and here)

## Hypothesis
The small gain of exp 022 (3,200 sims, K=2: +527 vs +490, 55% head to head, one seed) is real, appears on a second seed, and grows with more games.

## Setup
Config of exp 022 run B (3,200 sims, K=2, lambda 0.25, mix targets, 200 games per iteration, 400 gradient steps, Rust engine). Seed 0 continued from iteration 60 to 120 (24,000 games, 4,030 s); seed 1 trained from scratch for 60 iterations (5,055 s). Ladder: 300 games per pair, nets played as `az-honest:<ckpt>:200:4`, 28 pairs, 1,938 s.

## Result (one ladder, Random = 0, 95% bootstrap interval)
| player | rating |
|---|---|
| 3,200 sims K=2, seed 0, iteration 120 (24,000 games) | +572 [+541, +600] |
| 3,200 sims K=2, seed 1, iteration 60 | +560 [+532, +589] |
| 3,200 sims K=2, seed 0, iteration 60 | +551 [+524, +579] |
| honest tree search, 800 sims | +515 [+488, +540] |
| 800 sims K=2 lambda 0.25, iteration 60 (exp 017) | +498 [+471, +526] |
| honest tree search, 200 sims | +430 [+406, +462] |
| Greedy | +68 |
Head to head (row's win rate, 300 games): seed 0 iteration 120 beats seed 0 iteration 60 54%, seed 1 iteration 60 54% (seed 1 vs seed 0 iteration 60: 51%), tree search 800 59%, the 800-sim net 59%. Seed 0 iteration 60 beats tree search 800 56% and the 800-sim net 56%; seed 1 iteration 60 beats both 56%. Training evals vs Random / Greedy: seed 0 iterations 60 / 80 / 100 / 120: 97/95, 97/94, 95/96, 97/93; seed 1 at 60: 98/91.

## Conclusion
Supported. Both seeds at 12,000 games land at +551 and +560, about 50-60 above the 800-sim net (+498) and 35-45 above 800-sim tree search (+515) in the same ladder, and both win 56% against each (n=300 each; individually borderline, together consistent). The seed-0 net improves a little more from 12,000 to 24,000 games (+21 in rating, 54% head to head) and at 24,000 games beats tree search at 800 sims 59% (CI roughly 53-64%), the first net clearly above that bar. The gain of 4x more targets simulations is therefore about +50-70, smaller than the +100 of the previous 4x and than the ~86 of tree search, but real. Caveats: ratings differ across ladders (the 800-sim net was +451, +490, +498 in three ladders), only same-ladder numbers should be compared; the top of the scale is compressed (all beat Random 97-98%).
Cost: self-play 56-64 s per 200-game iteration (Rust engine), a 120-iteration run ~2.2 h including 3,200-sim evaluations.
Next: exp 024 (jobs 056-058) continues seed 0 to 200 and seed 1 to 120 and rates all of them.
