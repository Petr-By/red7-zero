# 013-ablations - step 4 of experiments/010-diagnose/PLAN.md
Date: 2026-10-15   Code: 7697b57
One change per run versus exp 008 seed 0 (200 games per iteration, 200 sims, K=4, 'mix' lambda 0.5, 400 gradient steps, lr 1e-3, net 256x6), 60 iterations (12,000 games), seed 0, evals every 5 iterations (jobs 023-027). Each run: config.json, metrics.jsonl (checkpoints stay on the Mac).

## Hypothesis
Something in the training setup holds the net below tree search; a change that adds >= 30 rating points over the iteration-60 baseline (+299 / +294) is a candidate. Single seed, so any candidate must be confirmed.

## Result
Rating at iteration 60 (exp 014 ladder) and evals pooled over iterations 40-60 (about 500 games each; 95% Wilson):

| change | rating | vs Random | vs Greedy | minutes |
|---|---|---|---|---|
| baseline (two seeds) | +299 / +294 | 86% [84,88] | 75% [72,77] | ~37 |
| value lambda 0.25 | +332 [+309, +362] | 91% [88,93] | 78% [74,81] | 50 |
| value lambda 0.25, second seed (seed 1; job 032) | +328 [+296, +362] | 91% [88,93] | 77% [73,80] | 34 |
| net 384x8 | +286 [+264, +316] | 86% [83,89] | 73% [69,77] | 89 (self-play 77 s per iteration) |
| 800 gradient steps | +265 [+239, +294] | 85% [81,88] | 72% [67,75] | 50 |
| cosine LR 1e-3 -> 1e-4 | +259 [+232, +286] | 85% [81,87] | 72% [68,76] | 46 |
| value lambda 0.75 | +233 [+204, +258] | 81% [77,84] | 63% [58,67] | 44 |

## Conclusion
Only two readings are above noise. (1) Weighting the game result more in the value target hurts (lambda 0.75: 66 points below baseline, both intervals clear of it; consistent with the game-only label not learning, L-018). (2) Lowering it to 0.25 may help: +33 over the better baseline with intervals touching ([+309,+362] vs [+273,+329]); it also edges the baseline in the evals (91% vs 86% against Random). Candidate, not adopted: one seed, 120 games per pair. A bigger net (3x the cost per iteration), more gradient steps and a cosine decay show no gain at 12,000 games; the last two are slightly below baseline (inside the interval for 800 steps, not for cosine, about -40). So at this data size the net is data/target-limited, not capacity- or optimiser-limited. Caveats: all at 60 iterations, which is the early phase of the long run; effects at 300 iterations are unknown; the lr decay is per-iteration over only 60 iterations.

## Update 2026-10-15: lambda 0.25 second seed (job 032, experiments/013-ablations/lam025_s1)
Seed 1 rates +328 [+296, +362] in the exp 018 ladder (seed 0: +347 in the same ladder, +332 in exp 014), against baselines +298 / +298 in that ladder. Both seeds are above both baselines (+30 to +50, each interval about +-30), and the two seeds agree within noise. Evals at iterations 40-60: vs Random 91%, vs Greedy 77% (baseline 86% / 75%). So lambda 0.25 gives a small but consistent gain at 12,000 games (L-029). Whether it still helps at 60,000 games, or together with stronger search, is untested.
