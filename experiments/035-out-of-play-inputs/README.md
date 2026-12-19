# 035-out-of-play-inputs
Date: 2026-10-19   Code: 4373f6a

## Hypothesis
With the out-of-play cards in its input (409 inputs), a network warm-started from iteration 360 and trained 4 h more at the same settings beats iteration 360 at equal search (raw, 200 and 800 sims) by >= 55%

## Setup
Job 072 on the Mac (071 failed at the start: wrong evaluation opponent), 9 processes: rebuild r7core (409-number input), rules tests, then
train.py --engine full --out experiments/035-out-of-play-inputs/net --init <exp 029 iteration 360> (new inputs start at zero weight) with the exp 029 settings:
800 sims, K=2, lambda 0.25, 200 games per iteration, fresh 100k buffer, 4 h. In-training evaluation off.
Ladder, 200 games per pair: new net and iteration 360, each raw and with 200- and 800-sim search (K=4), tree
search with 3,200 random playouts, random. Only change vs exp 033's control: the input (and a fresh buffer and
optimizer, as any warm start).

## Result
Training: 4 h, 272 iterations, 54,400 games (55 s per iteration); policy loss 0.52 -> 0.58, value loss 0.11.
Ladder on the old 7 rule (job072.log, ratings.md), 200 games per pair; new = iteration 270 with 409 inputs:

| new vs iteration 360 | new wins (Wilson 95%) |
|---|---|
| raw network | 46% [40, 53] |
| 200-sim search | 49% [42, 56] |
| 800-sim search | 44% [37, 50] |
| 200-sim search, CORRECTED 7 rule (job 074, 400 games) | 52% [47, 57] |

Ratings (old rule, anchor random = 0) in ratings.md; tree search 3,200 +895.

## Conclusion
Refuted: seeing the out-of-play cards gives no measurable gain (4 comparisons within 44-52%; at 800 sims the old
net is slightly ahead, 56% [50, 63]). The ~5% better value prediction of exp 034's probes does not turn into
playing strength, as expected given that the search already deals hidden cards without them. Keep iteration 360
as the advice net. Fifth lever without gain after more games (L-047), more test-time search (L-048), stronger
targets (L-049) and value calibration (L-050): the 256x6 network has plateaued (L-052).
