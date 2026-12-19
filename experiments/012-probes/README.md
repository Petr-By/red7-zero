# 012-probes
Date: 2026-10-15   Code: a0c0bf6   (step 2 of experiments/010-diagnose/PLAN.md)

## Hypothesis
Part of the gap to tree search is the net itself: its raw policy agrees less with a strong honest teacher than tree search does, and its value head predicts outcomes worse; the weak spot may depend on the game phase.

## Setup
`scripts/probe_net.py` (job 021, 145 s per net): 40 complete games of the net (honest AZ, 200 sims, K=4) against honest UCT `fair:200:5:value`; 1,500 sampled decisions with more than one legal action. Teacher = honest UCT with 3,200 simulations over K=10 worlds, per-action mean value q (rollout score difference, tanh(diff/20), mover view). `teacher2` = the same teacher with another seed (noise floor). Metrics: top-1 agreement with the teacher's best action and regret = q(best) - q(chosen), by phase = cards in the mover's hand (early >= 6: 718 positions, mid 4-5: 472, late <= 3: 310). Value head: Spearman(net value, teacher best q) and AUC for predicting the game winner. Nets: exp 008 seed 0 iteration 60 and iteration 20.

## Result
All phases, iteration-60 net (iteration 20 in brackets): mean regret net_raw 0.102 [0.125], net + 200-sim search 0.095 [0.103], tree search 200 0.069 [0.068], teacher2 0.038 [0.038], random 0.165 [0.166]. Top-1 agreement: 24% [18%], 26% [22%], 29% [29%], 47% [43%], 12% [12%].
By phase (iteration 60, top-1 / regret): early: net raw 14% / 0.098, net + search 15% / 0.096, tree search 14% / 0.080, teacher2 32% / 0.043. Mid: 25% / 0.104, 26% / 0.097, 29% / 0.074, teacher2 53% / 0.040. Late: net raw 45% / 0.109, net + search 49% / 0.089, tree search 66% / 0.038, teacher2 73% / 0.024.
Late-game raw regret barely moved with training: 0.107 (iteration 20) -> 0.109 (iteration 60), while early-game raw regret improved 0.128 -> 0.098.
Value head (iteration 60 [20]): Spearman with the teacher's best q 0.69 [0.62] overall (early 0.76, mid 0.68, late 0.62); AUC for the game winner 0.58 [0.62] against 0.63 [0.71] for the teacher's own q (different games at the two iterations).
Tables: net008_i060.md, net008_i020.md (+ json).

## Conclusion
Supported, with limits. The gap to tree search sits in the late game: with <= 3 cards in hand tree search is nearly as good as the second teacher (regret 0.038 vs 0.024), the net with its search is not (0.089), and the net's raw late-game policy did not improve between iterations 20 and 60. Early on every player is far from the teacher (even teacher2 agrees with teacher 1 only 32% of the time), so the early game is mostly noise-limited and not where the rating gap comes from. The value head tracks the teacher moderately (Spearman 0.6-0.8), least in the late game. This fits the exp 011 result (search adds little because leaf evaluations are the bottleneck) and suggests looking at how late-game positions enter the training data and targets (policy targets from 50-simulation worlds, round-end values), but this exp does not show the cause. Caveats: positions come from games of the net against tree search (a particular distribution), the teacher is itself a noisy rollout-based estimate, one net per iteration, regret is measured in the teacher's units (rollout score difference), not in win probability.
