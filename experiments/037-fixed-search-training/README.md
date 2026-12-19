# 037-fixed-search-training
Date: 2026-10-20   Code: ff33238

## Hypothesis
Training iteration 360 further on the corrected 7 rule with the fixed search (forced moves exact, 409 inputs) for 8 h makes it stronger than iteration 360 at equal search on the corrected rules (>= 55%), unlike the same warm start without the fixes (exp 035)

## Setup
Job 078 on the Mac, 9 processes, r7core with the corrected 7 rule (job 073) and the search fixes (job 077: forced
moves expanded without a network call, also in self-play; exact=True).
train.py --engine full --init <exp 029 iteration 360> (409 inputs, new ones at zero weight), exp 029 settings: 800
sims, K=2, lambda 0.25, 200 games per iteration, 100k buffer, 8 h. Same as exp 035 except: corrected 7 rule, fixed
search, 8 h instead of 4.
Ladder on the corrected rules with the fixed search, 200 games per pair: new net and iteration 360, each raw and with
200- and 800-sim search (K=4), tree search with 3,200 random playouts, random.

## Result
Training: 8 h, 557 iterations, 111,400 games (51 s per iteration); policy loss 0.53 -> 0.60, value loss 0.11.
Search during training: job 077 build (forced moves without a network call; root try-all is off with noise).
Ladder on the corrected rules (same build), 200 games per pair; new = iteration 550:

| new vs iteration 360 | new wins (Wilson 95%) |
|---|---|
| raw network | 41% [34, 48] |
| 200-sim search | 51% [44, 58] |
| 800-sim search | 44% [37, 50] |

Ratings (ratings.md, anchor random = 0): old 800 +1137, new 800 +1117, old 200 +1086, new 200 +1055, old raw +945,
new raw +910, tree search 3,200 +899.

## Conclusion
Refuted: no gain, the same picture as exp 035 without the fixes (46/49/44%); the raw policy is even slightly worse.
The corrected 7 rule and exact forced moves do not change playing strength measurably (both are rare situations).
Iteration 360 stays the advice net. The later search fixes (own-turn try-all, values averaged over deals; job 079)
only act without noise, i.e. at play time and in evaluation, and were not part of this run (L-054).
