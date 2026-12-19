# 051-score-head
Date: 2026-11-18   Code: fa6b472

## Hypothesis
A score head (round score difference in points, linear) used by the search next to the value makes the agent stronger than an identical control, and than 360, because small point differences between moves stop being buried in the squashed value.

## Setup
Why: in a recorded position (tests/data_gumbel.json) the search missed a +14 turn for +10; the values of +10/+12/+14 are ~0.60/0.66/0.72 on our
squashed scale (0.75 tanh(diff/20) + 0.25 game), so 2 points are ~0.06, below the network's error and the deal noise;
visits (and policy targets) then follow the prior. Gumbel (049, 050) did not fix it. Here the net gets a second head:
score difference after the round / 20, linear (no tanh, no game term), clipped to +-1.5 (30 points), MSE weight 0.25,
last layer zero-initialised. The search value becomes v + beta * clip(score, +-1.5) with beta = 1.0 (network leaves and
exact finished rounds alike), so self-play visits/policy targets see point differences ~2-3x larger than before.
Arms (job 095, Mac, sequential, 6 h each, warm start from 360, lr 3e-4, 800 sims K=2, lambda 0.25, 458 inputs, seed 11):
S = --score-beta 1.0; C = control, identical without the score head. Last checkpoints, no pick (L-070 winner's curse).
Tests at 1600 sims K=4: S (score search) vs C 1,000 games; S vs 360 1,000 games; S score search vs S plain search 400.
Code: r7core Params.score_beta + Game::diff0 + search terminal_value, FSelfPlay results["score"]; Red7Net(score=True)
forward3, FastNet.trunk3, trainer score loss, CompactReplay optional score, train.py --score-beta, bot azs-search;
tests/test_score_head.py.

## Result
Training (6 h each): S 437 iterations / 87k games (ploss 0.77 -> 0.63, vloss ~0.12, score loss 0.14 -> 0.12, i.e.
~7 points typical error); C 450 iterations / 90k games (ploss 0.78 -> 0.55, vloss ~0.15). ~47 s per iteration.
Last checkpoints S/430, C/450. All matches at 1600 sims K=4:
- **S (score search) vs C: 48.5% [45.4, 51.6]** (1,000 games)
- **S (score search) vs 360: 51.7% [48.6, 54.8]** (1,000 games)
- **S score search vs S plain search: 46.5% [41.7, 51.4]** (400 games; the score term in the search does not help)
Job 095: 58,262 s.

## Conclusion
Not supported. The score head learns (score loss falls) but neither its training effect nor its use in the search
makes the agent stronger; at play time the score term is if anything slightly worse. Side finding: warm-starting from
360 at lr 3e-4 for 6 h did not drift down (S ~ 360, S ~ C), unlike exp 047 at lr 1e-3 (L-067) - but also gained
nothing. L-071.
