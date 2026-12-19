# 006-scale-search
Date: 2026-10-13   Code: 3149e8d

## Hypothesis
Scaling the search budget (200 sims, K=4) and games per iteration (200) shows where honest AlphaZero self-play flattens, how many hours that takes on the M5, and whether the curve is reproducible across two seeds; target is the ~91% of a plain honest tree search against Random and Greedy.

## Setup
Starting point: exp 005 run2 (100 sims, K=4, 100 games/iter, 200 grad steps, value target 'mix'): 45% -> 71% vs Random, 36% -> 56% vs Greedy in 3,000 games (L-019), not converged; plain honest tree search reaches ~91% vs both (L-008).
Changes vs run2: 2x search (200 sims/move, K=4 -> 50 sims/world), 2x games per iteration (200) with 2x gradient steps (400), replay buffer 200k, 60 iterations (12,000 games), evaluation every 2nd iteration (100 games per opponent, same search settings as training, so the baseline differs from exp 005's), two seeds (0, 1). Value target unchanged ('mix' 0.5).
Command (seed 0; seed 1 identical with --seed 1 --out .../seed1):
`python scripts/train.py --out experiments/006-scale-search/seed0 --iters 60 --games-per-iter 200 --grad-steps 400 --batch 256 --sims 200 --K 4 --eval-games 100 --eval-every 2 --save-every 5 --procs 8 --value-mode mix --value-lambda 0.5 --buffer 200000 --seed 0 --max-seconds 18000`
Stop early by creating a file named STOP in the run folder (stops after the current iteration); delete it and rerun the same command to continue.
Estimated cost: ~145 s per iteration -> ~2.4 h per seed on the M5 (8 procs). Metrics per iteration incl. seconds per phase: seed*/metrics.jsonl.
Monitoring rule: poll the first ~10 iterations; stop the run (STOP file) if win rates are not clearly above exp 005 run2 at the same number of games.

## Result
Both seeds ran all 60 iterations (12,000 self-play games each). Win rate over complete games to 40 points, evaluated every 2nd iteration with 100 games per opponent; each cell pools the evaluations in the block (about 500 games per cell), 95% Wilson CI. Iteration 0 = untrained net (100 games).

| iterations | self-play games | seed 0 vs Random | seed 1 vs Random | seed 0 vs Greedy | seed 1 vs Greedy |
|---|---|---|---|---|---|
| 0 (untrained) | 0 | 49% [39,59] | 44% [35,54] | 46% [37,56] | 36% [27,46] |
| 1-10 | 200-2,000 | 70% [66,74] | 68% [64,72] | 56% [52,60] | 57% [53,61] |
| 11-20 | 2,200-4,000 | 74% [70,77] | 74% [70,78] | 63% [59,67] | 64% [59,68] |
| 21-30 | 4,200-6,000 | 81% [78,85] | 83% [79,86] | 66% [62,70] | 68% [64,72] |
| 31-40 | 6,200-8,000 | 82% [78,85] | 81% [78,84] | 71% [66,74] | 75% [71,79] |
| 41-50 | 8,200-10,000 | 86% [82,88] | 84% [80,87] | 73% [69,77] | 72% [68,76] |
| 51-60 | 10,200-12,000 | 85% [82,88] | 89% [86,91] | 75% [71,79] | 76% [72,80] |

Last 20 iterations, both seeds pooled (n = 2,000 games per opponent): 85.8% [84.2, 87.3] vs Random, 74.2% [72.2, 76.0] vs Greedy.
Milestones (mean of 3 consecutive evaluations): >= 80% vs Random first at iteration 26 (5,200 games) in BOTH seeds; >= 70% vs Greedy first at iteration 32 (6,400 games) in BOTH seeds.
Cost (old engine, 8 procs): self-play median 111 s per iteration (200 games, ~10.7k positions), 400 gradient steps ~4 s, evaluation ~43 s. Seed 0: 3.58 h wall-clock. Seed 1: 5.0 h in its first session (the Mac slept: iterations 44-45 took ~50-60 min each, then the --max-seconds cap stopped it) + 0.6 h after resuming (job 012). The uninterrupted cost is about 3.6 h per seed.

## Conclusion
Supported, with limits. The learning curve is reproducible: two independent seeds agree within the CI in every block and hit both milestones at the same iteration. Realistic answer to "how long to converge": about 80% of the final strength is reached after ~5,000-6,500 games (26-32 iterations, ~1.5-2 h with the old engine, ~15 min with the fast engine of exp 007); vs Random the curve is flat from ~iteration 40 (8,000 games) at ~85%; vs Greedy it is still creeping up (~+1-2 points per 10 iterations, not significant per block) at 12,000 games, so it has NOT converged there. Both ends stay below the ~91% of a plain honest tree search with 200 simulations (L-008), so at this size the trained net + 200-sim search is not yet better than tree search alone. What the curve does not tell: how far the plateau is from perfect play (unknown, see L-020), and whether more simulations per world, a larger net or a longer run lift it (B-015, B-017).
