# 024-targets-3200-long - does the 3,200-sim net keep improving past 24,000 games?
Date: 2026-10-16   Code: 25e6314   (jobs 056 seed 0 from iteration 120 to 200, 057 seed 1 from 60 to 120, 058 ladder; training files in experiments/022-targets-3200/s3200k2_lam025 and experiments/023-targets-3200-b/s3200k2_lam025_seed1)

## Hypothesis
The 3,200-sim K=2 net (exp 023) keeps improving with more games, or plateaus again at a level set by its targets.

## Setup
The exp 023 runs resumed with the same config (3,200 sims, K=2, lambda 0.25, 200 games per iteration): seed 0 to iteration 200 = 40,000 games (job 056, 5,553 s), seed 1 to iteration 120 = 24,000 games (job 057, 4,481 s). Ladder: 9 players, 300 games per pair, nets played as `az-honest:<ckpt>:200:4` (job 058, 3,098 s).

## Result (one ladder, Random = 0, 95% bootstrap interval)
| player | rating |
|---|---|
| seed 0, iteration 200 (40,000 games) | +569 [+542, +600] |
| seed 1, iteration 120 (24,000 games) | +567 [+540, +596] |
| seed 0, iteration 120 (24,000 games) | +560 [+532, +589] |
| seed 1, iteration 60 (12,000 games) | +544 [+519, +574] |
| seed 0, iteration 60 (12,000 games) | +537 [+512, +569] |
| honest tree search, 800 sims | +505 [+478, +536] |
| 800-sim net (exp 017 lambda 0.25, iteration 60) | +500 [+474, +532] |
| Greedy | +68 |
Head to head (300 games): seed 0 iteration 200 vs iteration 120 52%, vs iteration 60 54%; seed 1 iteration 120 vs iteration 60 58%. Against honest tree search at 800 sims: seed 0 iteration 200 62%, seed 1 iteration 120 57%, seed 0 iteration 120 59%; against the 800-sim net: 61%, 53%, 59%. Training evals vs Greedy drifted from 95% (iteration 60) to 89-90% (iterations 160-200) on seed 0 (single 100-game evals, noise).

## Conclusion
Both seeds gain about +23 between 12,000 and 24,000 games (+537 -> +560, +544 -> +567) and seed 0 gains only +9 from 24,000 to 40,000 games (+560 -> +569, head to head 52%): a plateau at about +565, about 60 points above honest tree search at 800 sims (+505) and about 65 above the 800-sim net (+500), winning 57-62% against both. Same pattern as the earlier setups: the net saturates at a level set by the search that makes its targets, each 4x of target search buying less (200 -> 800: ~+100, 800 -> 3,200: ~+60).
Caveat: single ladder; ratings across ladders drift by ~35 (the 800-sim net was +451 to +500 in four ladders), so only same-ladder numbers are compared. Next: exp 025 probes 12,800 sims (jobs 059-060).
