# 001-info-leak
Date: 2026-10-12   Code: written before the first commit of this work; committed afterwards to Petr-By/red7 main

## Hypothesis
A search that expands the TRUE state (sees the opponent's hand and the draw-deck order), as the repo's MCTS does, is much stronger than an honest search of the same budget that only sees what a real player sees. The gap measures how much the current design leaks.

## Setup
New file `evaluation/uct_bots.py`: ONE shared UCT (random rollouts to depth 30, value tanh(score diff / 20), same as MCTSBot) with three modes:
- `true` ("cheat"): one tree on the true state. `split`: K trees on the true state (control for splitting the budget).
- `fair` ("honest"): K trees, each on a world where opponent hand + deck order are re-sampled from the unknown cards (determinization / PIMC); root results pooled.
Tests (`tests/test_uct_bots.py`) prove the honest bot decides identically if hidden cards are swapped, and that determinization keeps all public info.
Matches via `scripts/evaluate.py` (seat-balanced, game i uses seed i, Wilson 95% CI), 1v1 Advanced, 40 points. Raw results in `runs/*.json`, console output in `runs/console_summary.txt`, chart `info_leak.png` made by `plot.py`.

## Result
Win rate against Greedy (honest = K=5 worlds, pooled-mean-value aggregation):
| simulations | cheat | honest |
|---|---|---|
| 50 | 99% (n=100) | 82% (n=100) |
| 200 | 100% (n=100) | 92% (n=100) |
| 800 | 100% (n=40) | 90% (n=40, CI 77-96%) |

Cheater vs honest bot, same budget: 97% (n=100, 50 sims), 96% and 98% (two seed blocks, 200 sims), 24/24 (800 sims, K=5). Other honest settings vs Greedy at 200 sims: K=10 value 84%, K=10 visit-count 79%. Honest bot (200 sims, K=5) vs Random: 91%.

## Conclusion
- SUPPORTED, and large: with identical budgets the cheating search beats the honest one ~97% of games, and the gap does not close up to 800 sims. Seeing the hidden hand is worth far more than 16x compute.
- The honest bot is still good (82-92% vs Greedy), so honest search works and `fair:200:5:value` is a usable non-cheating baseline.
- Consequence for the AlphaZero code: `mcts/search.py` has the same structural leak (it calls `step()` on the true state). Self-play data from it teaches the network decisions that need hidden cards it cannot see. The size of that effect for the AZ search itself is NOT measured here (UCT with rollouts, not the network search).
- First attempt was misleading: honest bot with 50 sims split over 10 worlds lost even to Random (29% vs Greedy, 36% vs Random; runs/fair50K10_*.json). Cause: ~5 simulations per tree against a mean root branching of 28 legal moves, so choices were near random and ties sometimes picked "forfeit". Pooling by mean value instead of visit counts and using fewer worlds fixed it; the `split` control (true state, same split) scored 96-100%, so splitting itself was not the problem once aggregation was right.
- Caveats: honest bot ignores belief updates from the opponent's moves and suffers from strategy fusion (PIMC); N=800 rows have small n; random-vs-random fluctuated 46%/51% across seed blocks in exp 000, so differences under ~4 pp need care (not relevant to the large gaps here).
