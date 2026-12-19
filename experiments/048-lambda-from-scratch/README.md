# 048-lambda-from-scratch
Date: 2026-10-27   Code: 86dd672

## Hypothesis
From scratch on the full rules, a value target with 60% game result (lambda 0.6) beats the current 25% (lambda 0.25) after 4.5 h each

## Setup
Job 090: two arms FROM SCRATCH in parallel (4 processes each), 4.5 h each, same seed 7, current rules (give-up rule,
known hand cards, 458 inputs), 800 sims, K=2, 200 games per iteration, lr 1e-3: L25 = value target 0.75 * round +
0.25 * game (current); L60 = 0.40 * round + 0.60 * game (proposed alternative). L25 reached iteration 215 (43,000 games),
L60 282 (56,400 games; shorter games, more give-ups). Ladder: last checkpoints raw and with 200-sim search, plus 360
with 200-sim search, 200 games per pair.

## Result
| pair | first wins (Wilson 95%) |
|---|---|
| L25 vs L60, raw | 79.0% [72.8, 84.1] |
| L25 vs L60, 200-sim | 83.5% [77.7, 88.0] |
| L25 vs 360, 200-sim | 42.5% [35.9, 49.4] |
| L60 vs 360, 200-sim | 6.5% [3.8, 10.8] |
Ratings (random = 0): 360 200-sim +1052, L25 200-sim +994, L25 raw +720, L60 200-sim +689, L60 raw +511.
Training losses at 40,000 games: L25 policy 0.633 / value 0.131; L60 0.845 / 0.152 (L60 learns far slower).

## Conclusion
Refuted, clearly: more weight on the game result makes learning much slower on the full rules too (as L-028/L-029 on
the old rules): one game result labels a long run of positions, a noisy target. Lambda 0.25 stays. Side result: from
scratch, lambda 0.25 reaches ~42% vs 360 (200-sim) after 4.5 h / 43k games. L-068.
