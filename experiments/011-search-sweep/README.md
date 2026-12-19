# 011-search-sweep
Date: 2026-10-15   Code: a0c0bf6   (step 1 of experiments/010-diagnose/PLAN.md)

## Hypothesis
If the net's evaluations are the limit, giving the same net more search should help little while honest tree search (random rollouts) keeps gaining from more simulations; if the sampled worlds are the limit, the rating should depend mostly on K and simulations per world.

## Setup
Net = exp 008 seed 0, iteration 60 (`az-honest:<ckpt>:<sims>:<K>`), played at 50/200/800 simulations (K=4) and at K=2/4/8 (200 simulations), next to honest UCT `fair:200:5:value` and `fair:800:5:value`, Greedy and Random. Round-robin, 100 seat-balanced complete games per pair (500 for Random vs Greedy), `scripts/gauntlet.py` then `scripts/rating.py --anchor random --boot 300` (job 020, 735 s on the M5).

## Result
Ratings (Random = 0, 95% bootstrap interval). Names: net `S:K` = iteration-60 net with S simulations and K worlds.

| player | simulations per world | rating |
|---|---|---|
| fair:800:5:value (tree search) | 160 | +482 [+449, +525] |
| fair:200:5:value (tree search) | 40 | +396 [+361, +433] |
| net 800:4 | 200 | +338 [+309, +374] |
| net 200:2 | 100 | +336 [+303, +372] |
| net 200:4 (the setting used in training) | 50 | +315 [+281, +347] |
| net 50:4 | 12 | +298 [+258, +331] |
| net 200:8 | 25 | +294 [+257, +330] |
| Greedy | | +78 [+54, +107] |
| Random | | 0 |

Head to head (row beats column, n=100): tree search 800 beats net 800:4 74%, net 200:4 72%; tree search 200 beats net 200:4 58%, net 800:4 54%; net 800:4 beats tree search 200 in 46% of games (parity within the interval).
Ratings are only comparable inside one ladder: the same tree search scored +355 in exp 009 (different roster); both intervals overlap.

## Conclusion
Supported, with limits. (1) Search helps the net very little: 16x more simulations (50 -> 800) adds ~40 rating points (+298 -> +338, each interval +-35), while tree search gains ~86 points from 4x (200 -> 800). With the same worlds the net's leaf evaluations cap what search can add - consistent with the evaluation quality (value and policy) being the main limit; exp 012 looks at that directly. (2) Simulations per world matter: ordered by sims/world the net goes 12 -> +298, 25 -> +294, 50 -> +315, 100 -> +336, 200 -> +338, saturating around 100; K=2 with 200 simulations (+336) is about as good as K=4 with 800 (+338) and 20 points above the training setting K=4/200, so K=2 or more simulations is a cheap candidate improvement (B-015; not significant on its own, each interval is +-35). (3) The net at 800 simulations reaches parity with 200-simulation tree search but is still ~145 points below 800-simulation tree search, so the honest bar keeps moving with compute. Caveat: one net, one seed, 100 games per pair.
