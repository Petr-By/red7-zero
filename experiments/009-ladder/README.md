# 009-ladder
Date: 2026-10-15   Code: 20931ac + scripts/rating.py

## Hypothesis
Win rate vs Random/Greedy saturates (L-020). A round-robin with strong anchors (honest tree search, cheating oracle) plus a Bradley-Terry fit (scripts/rating.py) gives one scale on which training progress and the distance to the strongest references can be read.

## Setup
Roster (9 players, 36 pairs, 100 seat-balanced complete games per pair, 500 for Random vs Greedy; game i uses seed i): Random, Greedy, `fair:200:5:value` (honest UCT, K=5 worlds, no learning), `oracle:200` (UCT on the true state, sees hidden cards: reference only), and trained nets used as `az-honest:<ckpt>:200:4` (200 sims, K=4): exp 008 seed 0 iterations 0, 20, 40, 60 and exp 006 seed 1 iteration 60.
Command: `python scripts/gauntlet.py --roster ... --games 100 --procs 8 --out experiments/009-ladder` then `python scripts/rating.py experiments/009-ladder/gauntlet.json --anchor random --boot 300` (job 016). Cost: 453 s on the M5 (8 procs).

## Result
Ratings (Elo scale, Random = 0, 95% parametric bootstrap interval); names shortened (nets are `az-honest:<ckpt>:200:4`):

| player | rating |
|---|---|
| oracle:200 (cheats) | +982 [+903, +1084] |
| fair:200:5:value (honest tree search) | +355 [+321, +390] |
| net, exp 006 seed 1, iteration 60 | +298 [+264, +333] |
| net, exp 008 seed 0, iteration 60 | +293 [+258, +330] |
| net, exp 008 seed 0, iteration 40 | +244 [+209, +279] |
| net, exp 008 seed 0, iteration 20 | +187 [+153, +220] |
| Greedy | +54 [+30, +77] |
| net, exp 008 seed 0, iteration 0 (untrained) | +6 [-27, +38] |
| Random | 0 |

Head to head: honest tree search beats the iteration-60 nets 58% (seed 0 net) and 59% (exp 006 seed 1 net) (n=100 each, CI ~[48,68]); the oracle beats every honest player 96-100%. Full matrix: gauntlet.md, raw pairs: gauntlet.json.

## Conclusion
Supported, with limits. (1) The rating scale shows progress that the win rate vs Random hid: +6 -> +187 -> +244 -> +293 for iterations 0 -> 20 -> 40 -> 60, still rising about 50 points per 20 iterations while the win rate vs Random had flattened. Two independent nets (exp 008 seed 0, exp 006 seed 1) end within 5 points of each other. (2) The trained net with 200-sim honest search is about 60 points below plain honest tree search (+355): it is not yet better than search without learning. (3) Knowing the hidden cards is worth about +630 over the best honest player, so "strong" has to be measured against honest players; the oracle is a ceiling for information, not a target. Caveats: 100 games per pair, so single pair results have CIs of +-10 points; ratings assume rough transitivity and the net-vs-tree-search pairs (not enough games) dominate the interval between them; one training seed per iteration number except iteration 60.
