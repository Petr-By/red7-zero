# 036-bigger-network
Date: 2026-10-19   Code: 2ee6e6a

## Hypothesis
A 512-wide 8-block network (5x the parameters) trained from scratch on the corrected rules with the 409-number input for 8 h beats iteration 360 (256x6) at equal search by >= 55% (raw, 200 and 800 sims, corrected rules): network capacity is the plateau's bottleneck

## Setup
Job 075 on the Mac, 9 processes, r7core with the corrected 7 rule (job 073) and the 409-number input.
Fresh run (no warm start): train.py --engine full --hidden 512 --blocks 8, otherwise the exp 029 settings (800 sims,
K=2, lambda 0.25, 200 games per iteration, 200 gradient steps of 256, lr 1e-3, 100k buffer), 8 h.
Ladder on the corrected rules, 200 games per pair: new net (last checkpoint) and iteration 360 (exp 029, 256x6,
311 inputs, trained on the old 7 rule), each raw and with 200- and 800-sim search (K=4), tree search with 3,200
random playouts, random. Caveat: iteration 360 never trained on the corrected 7 option, so part of any gain could
come from the rule rather than the size (exp 035's corrected-rules check: 52% for a 256x6 net, so small).

## Result
Training 8 h: only 101 iterations / 20,200 games (self-play ~280 s per iteration vs ~50 s for 256x6: the 5x larger
net is ~5x slower per search). At equal games it also learns slower: policy loss 0.64 at 20k games vs 0.56-0.59 for
the 256x6 run of exp 029 at 16-22k games (value loss lower, 0.096 vs 0.128).
Ladder on the corrected rules, 200 games per pair, stopped early (19 of 28 pairs, job075_partial.log; the
pairs with the big net at 800 sims take hours each and could not change the conclusion):

| pair | result (Wilson 95%) |
|---|---|
| new raw vs iteration 360 raw | new wins 39% [33, 46] |
| tree search 3,200 vs new raw / vs old raw | tree search wins 66% [59, 72] / 50% [43, 57] |
| new 200-sim search vs iteration 360 RAW (no search) | new wins only 47% [41, 54] |
| tree search 3,200 vs new 200-sim / vs old 200-sim | 35% [29, 42] / 23% [18, 30] |
| new raw vs old 200-sim / vs old 800-sim | 18% [14, 24] / 9% [6, 14] |

## Conclusion
Refuted, clearly: in an 8 h budget the 512x8 net is far weaker (raw 39% against iteration 360; with 200-sim
search it does not even beat iteration 360 without search). Capacity is not the cheap lever: the bigger net gets 5x
fewer games in the same time and learns slower per game. It might catch up with several nights of training, but
nothing here suggests it would pass the 256x6 plateau. Keep iteration 360 (L-053).
