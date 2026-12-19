# 032-search-scaling
Date: 2026-10-18   Code: d1b7cb8

## Hypothesis
With the iteration-360 full-rules AlphaZero net, playing strength keeps rising from 200 to 3200 simulations per move (>100 Elo from 800 to 3200 means search, not the network, is the bottleneck)

## Setup
Job 069 on the Mac (tools/queue/done/069-exp032-search-scaling.sh), 9 processes, full rules.
Net: newest checkpoint of exp 029 (`ls experiments/029-full-rules-first-agents/az/ckpt_iter*.pt | sort -V | tail -1`).
Round robin, 200 games per pair (seats alternate), Bradley-Terry Elo anchored at random = 0, 300 bootstrap samples:
- az:<net> (raw network, no search)
- az-search:<net>:S:4 for S = 50, 200, 800, 3200 (S simulations per move, K = 4 sampled deals of the hidden cards)
- az-search:<net>:800:8 (same 800 simulations spread over 8 deals: does K matter at fixed budget?)
- rollout:3200:4 (tree search with random playouts, no network) and random, as fixed references.

## Result
Finished in 2 h 8 min (job069.log). Ratings (ratings.md, anchor random = 0, 95% bootstrap interval):

| player (iteration-360 net) | rating | 95% interval | time per move vs 200 sims |
|---|---|---|---|
| search 3,200 sims, K=4 | +1190 | [+1113, +1228] | ~16x |
| search 800 sims, K=4 | +1154 | [+1068, +1192] | ~4x |
| search 800 sims, K=8 | +1093 | [+1013, +1128] | ~4x |
| search 200 sims, K=4 | +1062 | [+980, +1101] | 1x |
| search 50 sims, K=4 | +997 | [+914, +1034] | ~0.25x |
| raw network (no search) | +936 | [+860, +970] | ~0 |
| tree search, random playouts 3,200, K=4 | +893 | [+815, +926] | |

Head to head (200 games, Wilson 95%): 3,200 beats 800 (K=4) 58% [51, 64]; 800 beats 200 66% [60, 73];
200 beats 50 58% [51, 65]; 50 beats raw 59% [53, 66]; 800 K=4 beats 800 K=8 55% [48, 62]; 3,200 beats raw 82%.
Gain per 4x simulations: 50 -> 200 +65, 200 -> 800 +92, 800 -> 3,200 +36 (head to head ~+55).

## Conclusion
Refuted (threshold >100 Elo for 800 -> 3,200): search at play time is worth up to ~+250 over the raw network, but
returns flatten after 800 simulations (+36 rating, 58% head to head, for 4x the time). So with this network, search
is nearly used up and the network is now the main bottleneck. At a fixed budget of 800, more sampled deals (K=8)
are worse than K=4 (fewer simulations per deal).
Next: improve the network: retrain on the full rules with 3,200-simulation self-play targets (on the reduced rules
this gave ~+60, L-036/L-037) and/or a bigger network. -> L-048.
