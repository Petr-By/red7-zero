# 022-targets-3200 - 3,200-simulation targets in self-play (K=8 and K=2)
Date: 2026-10-15/16   Code: 019ba7b   (jobs 050, 051, 052; Rust engine)

## Hypothesis
The 800-sim net has plateaued at the strength of its own targets (L-033), so 4x more simulations in self-play should lift it again, by roughly the ~86 points per 4x that honest tree search gains (L-025). K=8 (400 sims per world) might use the budget better than K=2 (1,600 per world), because sims per world saturate near 100 (L-025).

## Setup
Same as the strong-search stack (exp 019, lambda 0.25, mix targets, 200 games per iteration, 400 gradient steps, batch 256, seed 0, 60 iterations = 12,000 games) except `--sims 3200` with `--K 8` (job 050) or `--K 2` (job 051), `--engine rust`. Ladder (job 052): 240 games per pair, nets played as `az-honest:<ckpt>:200:4`.

## Result (one ladder, Random = 0, 95% bootstrap interval)
| player | rating |
|---|---|
| 3,200 sims, K=2, iteration 60 | +527 [+497, +563] |
| 3,200 sims, K=8, iteration 60 | +507 [+476, +543] |
| honest tree search, 800 sims | +503 [+470, +540] |
| 800 sims K=2 lambda 0.25 (exp 017), iteration 60 | +490 [+456, +530] |
| honest tree search, 200 sims | +426 [+392, +464] |
| Greedy | +70 |
Head to head (240 games): K=2 vs K=8 49/51, K=2 vs tree 800 56%, K=2 vs 800-sim stack 55%, K=2 vs tree 200 67%; K=8 vs tree 800 50%, vs 800-sim stack 51%, vs tree 200 60%; 800-sim stack vs tree 800 50%.
Training evals at iteration 60 (100 games): K=8 98% / 98% vs Random / Greedy, K=2 97% / 95% (800-sim stack: 96% / 91%).
Cost: self-play per 200-game iteration K=2 about 64 s (flat), K=8 47 s in the first 10 iterations and 91 s in the last 10 (cause not found: positions per iteration rose only 16%, no machine log was running); whole runs 4,619 s (K=8) and 5,248 s (K=2), including 100-game evals at 3,200 sims every 10 iterations (2-3 min each).

## Conclusion
Weakly supported at best. K=2 at 3,200 sims is +37 over the 800-sim stack in rating and wins 55% head to head (CI roughly 49-61%) and 56% against 800-sim tree search: a possible gain of the order of +30-40, not the ~+86 of the tree-search rule, and not separated from noise in a single seed. K=8 shows no gain (+17 in rating, 50-51% head to head), so spreading the budget over more worlds did not help at this size. Ratings of the top players are compressed (all beat Random 95-98%), so head-to-head numbers are the more useful read. Returns from stronger targets are diminishing: 200 -> 800 sims gave ~+100 (L-030), 800 -> 3,200 gives at most ~+35. Follow-up (exp 023): continue K=2 to 120 iterations and a second seed, 300 games per pair.
Caveat: ladder-to-ladder swings of ~35 points (L-032); the 800-sim stack was +451 in ladder 019 and +490 here.
