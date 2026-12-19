# 025-targets-12800 - 12,800-sim targets: is another 4x of search worth it?
Date: 2026-10-16   Code: 5d8d0b4   (jobs 059 training, 060 ladder)

## Hypothesis
4x more target simulations (12,800 instead of 3,200, K=2, lambda 0.25) lift the net again, at equal numbers of self-play games.

## Setup
Config of exp 022/023 run B except `--sims 12800`, seed 0, 40 iterations = 8,000 games (job 059, 6,896 s; 100-game evals reduced to 50 games every 20 iterations). Ladder (job 060, 1,086 s): 300 games per pair, nets played as `az-honest:<ckpt>:200:4`; roster has the 3,200-sim net at the same 8,000 games (iteration 40) and at 12,000 games (iteration 60), the 800-sim net, tree search 800.

## Result (one ladder, Random = 0, 95% bootstrap interval)
| player | rating |
|---|---|
| 3,200 sims, iteration 60 (12,000 games) | +532 [+506, +565] |
| 12,800 sims, iteration 40 (8,000 games) | +493 [+468, +524] |
| honest tree search, 800 sims | +485 [+459, +512] |
| 800-sim net (exp 017 lambda 0.25, iteration 60) | +476 [+448, +511] |
| 3,200 sims, iteration 40 (8,000 games) | +475 [+451, +505] |
| Greedy | +64 |
Head to head (300 games): 12,800 (8k games) vs 3,200 (8k games) 50%; vs 3,200 (12k games) 45%; vs tree search 800 56%; vs the 800-sim net 52%. Training evals vs Random / Greedy: iteration 20 94% / 88%, iteration 40 90% / 90% (50 games each).
Cost: self-play 156 s per 200-game iteration on average (102-232 s) vs ~64 s for 3,200 sims: 2.4x (not 4x).

## Conclusion
No detectable gain at equal games. 12,800 sims is +18 in rating over 3,200 sims at 8,000 games (inside the intervals) and plays it even head to head (50%), at 2.4x the self-play cost. It also trails the 3,200-sim net at 12,000 games (45%), but that compares unequal games. This probe does not test the plateau (24,000+ games, ~4.3 h more); it only shows that 4x more search does not speed up early learning. Combined with L-030/L-036/L-037 (200 -> 800 ~+100, 800 -> 3,200 ~+60, 3,200 -> 12,800 ~0-20 at equal games), the search-budget lever looks nearly spent; further strength should come from better search (the determinization blind spots, B-011), a different signal, or finding out what the nets cannot do. Ladder-to-ladder drift: tree search 800 was +485 here, +505 and +515 in earlier ladders.
