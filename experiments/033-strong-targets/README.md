# 033-strong-targets
Date: 2026-10-19   Code: c547eae

## Hypothesis
Warm-starting the iteration-360 full-rules net and continuing self-play with 3,200-simulation targets (instead of 800) for 8 h gives a stronger network: >= +50 Elo over iteration 360 at equal test-time search (200 and 800 sims), and its raw policy improves too

## Setup
Job 070 on the Mac (tools/queue/done/070-exp033-strong-targets.sh), 9 processes.
- Warm start: copy state.pt (net + optimizer, iteration 368, 74k games) and buffer.pkl (100k positions with
  800-sim targets) from experiments/029-full-rules-first-agents/az to az/ here; train.py resumes from them.
- Only change vs exp 029: --sims 3200 (self-play search per move behind the policy targets); K=2, lambda 0.25,
  200 games per iteration, 200 gradient steps, same net (256 wide, 6 blocks). In-training evaluation off.
- Stop after 8 h (--max-seconds 28800). The old 800-sim positions leave the buffer after ~100k new positions.
- Ladder, 200 games per pair: new net and iteration 360, each raw and with 200- and 800-sim search (K=4),
  tree search with 3,200 random playouts, random. Bradley-Terry, anchor random = 0.

## Result
Training: 8 h, iteration 368 -> 527 (31,800 new games at 3,200 simulations, ~175 s per iteration; policy loss
0.61 -> 0.71 as the targets got sharper). Ladder 56 min (job070.log, ratings.md), 200 games per pair:

| pair (new = iteration 520 with 3,200-sim targets, old = iteration 360) | new wins (Wilson 95%) |
|---|---|
| raw network vs raw network | 53% [46, 60] |
| 200-sim search vs 200-sim search | 49% [42, 56] |
| 800-sim search vs 800-sim search | 50% [43, 57] |

Ratings (anchor random = 0): new 800 +1098, old 800 +1093, new 200 +1034, old 200 +1032, new raw +904, old raw +888,
tree search 3,200 +856.

## Conclusion
Refuted: no measurable gain (all three head-to-heads within 50 +- 4%, threshold was +50 Elo ~ 57%). Unlike the reduced
rules (L-036/L-037: +60 from 3,200-sim targets), stronger search targets do not improve the full-rules network from
this warm start. Together with L-047 (more games: no gain) and L-048 (more test-time search: little gain above 800),
the 256-wide 6-block network trained this way has plateaued at ~+1,100. Candidate levers left: network capacity /
input features (e.g. hand-size, scored cards, move history), a fresh run instead of a warm start, or a different
value target (L-049).
