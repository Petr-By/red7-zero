# 034-value-calibration
Date: 2026-10-19   Code: 4490197

## Hypothesis
The value head is miscalibrated, and its error grows with the number of out-of-play cards it cannot see (canvas cards under the top card + scored piles are not in the 311-number input)

## Setup
Cloud, 2 processes, 40 min: calibrate.py plays 600 self-play games with the iteration-360 net (exp 029) and the same
honest search as training (200 sims, K=2, moves sampled from the visit counts) and records 101,084 decisions:
network value for the mover, the training target (0.75 tanh(score difference after the round / 20) + 0.25 game
result), the game result, hand sizes, scores, and the out-of-play cards the network cannot see (canvas cards under
the top card + both score piles). analyze.py: error and calibration by group. probe.py: two identical small
networks (2x256) trained on the same 80% of games, A on the 311-number input, B on it + the 49 out-of-play cards,
held-out error on the other 20%, 3 splits.

## Result
analysis.txt: squared error vs target 0.137 overall (constant guess 0.432: 68% explained), bias -0.003. Calibration
is near perfect: in every value bin the mean value equals the mean target within 0.01, and the actual game win
rate rises 8%, 27%, 40%, 50%, 60%, 73%, 92% across the bins -1..+1. No error increase with more unseen
out-of-play cards (0.19 at 0 cards -> 0.12-0.13 at 11+; confounded with game stage, error falls late in the game:
0.19 at leader 0-9 points -> 0.10 at 30-39) or near the end of a round (hand <= 1 card: 0.12).
probe.txt: adding the out-of-play cards lowers held-out error by 4.5% (0.185 -> 0.177; splits +5.7%, +4.6%,
+3.2%), late game +4.8% (one split -0.4%), round endgames -1.5% (noisy: +2.3, +2.9, -9.7%). The probes are weaker
than our network (0.136), so this is a direction, not the size of the gain in the real network.

## Conclusion
Refuted as stated: the value head is well calibrated on average and its error does not grow with unseen
out-of-play cards; the +0.30 seen in one recorded endgame (true about -0.4) was an individual error, not a systematic bias.
But the information is useful: a network that also sees the out-of-play cards predicts ~5% better (consistent over
3 splits). Cheap to add (49 inputs; warm start possible by extending the first layer with zero weights). Not a
fix for the plateau on its own (L-050).
