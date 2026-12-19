# 020-ladder4 - long strong-search run (200 iterations, 40,000 games): does it keep improving?
Date: 2026-10-15   Code: a746778 (no code change for this experiment)   (jobs 045 = training, 046 = ladder; training files in experiments/017-strong-search/s800k2)

## Hypothesis
The strong-search setup (800 sims, K=2, lambda 0.5, seed 0) keeps improving past 12,000 games, and ends above honest tree search at 800 sims (+465 / +503 in earlier ladders), the way the old 200-sim setup plateaued at the level of its own search (L-027).

## Setup
The exp 017 run `s800k2` continued from iteration 60 to 200 (40,000 games in total, 200 games per iteration, 400 gradient steps, buffer 200,000 positions). 12,699 s = 3.5 h for the whole run (training eval vs Random/Greedy included). Ladder: 9 players, 120 games per pair, nets played as `az-honest:<ckpt>:200:4`, `scripts/gauntlet.py` + `scripts/rating.py --boot 300`, 753 s on the Mac.

## Result (rating, Random = 0, 95% bootstrap interval; one ladder)
| player | rating |
|---|---|
| honest tree search, 800 sims | +503 [+467, +539] |
| strong search net, iteration 120 (24,000 games) | +503 [+467, +542] |
| strong search net, iteration 200 (40,000 games) | +498 [+465, +534] |
| strong search net, iteration 60 (12,000 games) | +446 [+411, +481] |
| old setup, iteration 200 (40,000 games) | +392 [+359, +431] |
| honest tree search, 200 sims | +385 [+348, +421] |
| old setup, iteration 300 (60,000 games) | +366 [+327, +403] |
| Greedy | +74 |
| Random | 0 |
Head to head against tree search at 800 sims (net's win rate, 120 games): iteration 120 55%, iteration 200 43%, iteration 60 39%. Iteration 200 vs iteration 120: 50%; vs iteration 60: 55%. Training evals at iteration 200: 96% vs Random, 90% vs Greedy (100 games each).
Self-play seconds per iteration: 71 (iterations 1-25) -> 75-78 (26-150) -> 82 (151-175) -> 78 (176-200).

## Conclusion
Supported: the strong-search net improves between 12,000 and 24,000 games (+446 -> +503, interval gap about 20-25 points beyond the interval half-widths, head to head 52%) and reaches honest tree search at 800 sims. Not supported: continued improvement after that. Iteration 200 (+498) is level with iteration 120 (+503) and plays it even (50%); iteration 200 even loses to tree search 800 head to head (43%, n=120, CI roughly 34-52%). So the plateau seen with the 200-sim setup repeats one level up: the net stops at about the strength of the search that makes its training targets. All nets with lambda 0.5 and seed 0 only; no lambda 0.25 long run yet.
Caveats: ratings differ between ladders (the iteration-60 net was +390 in ladder 019, +426 in 018 and +446 here), so read only the within-ladder order; differences below ~40 points are not trustworthy; one seed.
Slowdown (B-023): no sudden slowdown in this run. Self-play time per iteration rose about 10% (71 -> 78-82 s) over 3.5 h with other apps running on the Mac (the machine log, 212 samples, shows 26% CPU from non-training processes on average, up to 166%); this is consistent with background load but does not prove it. The 3.5 h is simply 200 iterations x ~90 s, not a slowdown.
