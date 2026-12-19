# 005-train-honest
Date: 2026-10-13   Code: 250e0e4

## Hypothesis
Training the AlphaZero net with honest self-play (100 sims, K=4 worlds) raises its win rate against Random and Greedy well above the untrained baseline, and the curve flattens at a measurable number of self-play games and hours.

## Setup
Code: scripts/train.py (resumable; honest self-play via SelfPlayWorker(num_determinizations=K); compact replay buffer; eval vs Random and Greedy every iteration, iteration 0 = untrained baseline). Mac queue job 007.
run1: `python scripts/train.py --out experiments/005-train-honest/run1 --iters 30 --games-per-iter 100 --grad-steps 200 --batch 256 --sims 100 --K 4 --eval-games 100 --procs 8 --max-seconds 3300`
Metric: win rate of the net's own honest search (100 sims, K=4, temperature 0) over complete games to 40 points, 100 seat-balanced games per opponent, Wilson 95% CI. Per-iteration seconds per phase are in run1/metrics.jsonl (answers: how long to converge in practice).
Known simplifications: value target = game winner (+-1) while the tree uses tanh(score diff/20) at round end (B-002); constant LR 1e-3; no opponent-pool/gating.

## Result
**run1** (value target = game winner +-1, 100 sims, K=4, 100 games/iter, 200 grad steps/iter): stopped by hand at iteration 20 (2,000 self-play games, 18 min wall on the Mac, ~52 s/iteration: self-play ~27 s, training ~2 s, evaluation ~24 s). Raw: run1/metrics.jsonl.
- Baseline (untrained net, iteration 0): 45% [36,55] vs Random, 36% [27,46] vs Greedy.
- Iterations 1-20: win rate vs Random 41-64% (mean 50%), vs Greedy 32-49% (mean 41%); first-5 vs last-5 averages 48% -> 52% (Random) and 37% -> 41% (Greedy), i.e. at most +3-4 points, inside the +-10 point noise of 100-game evaluations. **No distinguishable learning.**
- Losses: policy loss 1.80 -> 1.57 (drifting up after iteration 8 as the buffer fills), value loss 0.23 -> 0.52 (rising): the value head is not learning to predict the game result from positions.
- Interpretation (hypothesis, not proven): the original value label gives all ~50 positions of a game the same +-1 (L-018), too weak a signal; the search has no rollouts, so a poor value means a poor search and a poor policy target.

**run2** (identical except value target 'mix' = 0.5 * round-level tanh(score diff/20) + 0.5 * game result): 30 iterations = 3,000 self-play games = 1,784 s (~30 min, ~59 s/iteration: self-play ~28 s, training ~2 s, evaluation ~25-30 s) on the M5, 8 procs. Raw: run2/metrics.jsonl. Win rate of the net's own honest search (100 sims, K=4, T=0), 5-iteration blocks (pooled n=500 games per cell, Wilson 95% CI):

| iterations | run1 vs Random | run2 vs Random | run1 vs Greedy | run2 vs Greedy |
|---|---|---|---|---|
| 0 (untrained baseline) | 45% | 45% | 36% | 36% |
| 1-5 | 48% [44,53] | 58% [54,63] | 37% [33,41] | 39% [35,44] |
| 6-10 | 46% [42,50] | 66% [61,70] | 43% [39,47] | 50% [46,54] |
| 11-15 | 52% [48,57] | 65% [61,69] | 43% [39,48] | 55% [50,59] |
| 16-20 | 52% [48,56] | 60% [56,64] | 41% [36,45] | 54% [50,59] |
| 21-25 | - | 63% [58,67] | - | 59% [54,63] |
| 26-30 | - | 71% [67,75] | - | 56% [52,61] |

- run2 learns: +20-25 points vs Random and +20 vs Greedy over baseline; run1 (game-only label) does not. Value loss in run2 stays low (0.10 -> 0.23) and policy loss falls 1.69 -> 1.28 and was still falling at iteration 30.
- Not converged and far from the ceiling: an honest tree search WITHOUT a network (fair:200:5:value) reaches ~91% vs both opponents (L-008). The net+search is at ~71% / ~56-59%.
- Evaluation noise: single-iteration points (n=100) swing +-10 points (e.g. 56-73% vs Random in consecutive iterations); read the 5-iteration blocks.

## Conclusion
Supported with a caveat. With the value target changed from 'game result for all ~50 positions' to a round-level/mixed label, honest self-play AlphaZero clearly improves over the untrained baseline within 3,000 games / 30 min (L-019); with the original label it does not (L-018). The caveat: one run per setting (no seeds repeated) and the cause is inferred from the comparison, not isolated beyond that single change. Not converged: still improving at iteration 30 and well below the 91% of a plain honest tree search. Next: scale the search budget and number of games to see where it flattens (exp 006).
