# 018-ladder2
Date: 2026-10-15   Code: 14a7665   (job 035)
Round-robin, 120 seat-balanced games per pair, `scripts/gauntlet.py` + `scripts/rating.py --anchor random --boot 300` (1,043 s). Raw: gauntlet.json / gauntlet.md; ratings: gauntlet_ratings.md / .json. Nets are played as `az-honest:<ckpt>:200:4` unless noted.

## Result (rating, Random = 0, 95% bootstrap interval)
| player | rating |
|---|---|
| strong-search net (exp 017, 800 sims K=2 in training), iteration 60, played 200:4 | +426 [+395, +457] |
| same net, played 800:2 | +417 [+389, +452] |
| honest tree search `fair:200:5:value` | +374 [+347, +410] |
| exp 008 seed 0 iteration 200 (40,000 games, old setup) | +366 [+333, +399] |
| lambda 0.25 seed 0, iteration 60 | +347 [+317, +375] |
| lambda 0.25 seed 1, iteration 60 | +328 [+296, +362] |
| exp 008 seed 0 iteration 60 (baseline) | +298 [+267, +332] |
| exp 006 seed 1 iteration 60 (baseline, other seed) | +298 [+269, +331] |
| Greedy | +79 [+55, +104] |
| Random | 0 |
Ratings are comparable only inside one ladder (tree search was +376 in exp 014, +396 in exp 011).
