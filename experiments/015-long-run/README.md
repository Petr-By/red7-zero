# 015-long-run - step 3 of experiments/010-diagnose/PLAN.md
Date: 2026-10-15   Code: 7697b57
The run itself lives in experiments/008-fast-replay/seed0 (metrics.jsonl, 301 lines, the checkpoints stay on the Mac): exp 008 seed 0 continued from iteration 60 to 300 (60,000 games, 200 games per iteration, 200 sims, K=4, value target 'mix', lambda 0.5; job 022).

## Hypothesis
If setup/search design is the limit, the net plateaus below honest tree search; if it is only training volume, it crosses the tree-search rating with more games.

## Result
Rating ladder (exp 014, 120 games per pair): iteration 60 +299, 100 +337, 200 +373, 300 +368, tree search `fair:200:5:value` +376 (intervals about +-30). The net reaches tree search at 200 sims between iterations 100 and 200 (40,000 games) and stays there: 200 -> 300 is flat. Head to head against tree search: iteration 200 wins 52%, iteration 300 wins 43% (n=120, both inside noise).
Evals during the run (100 games x 6 per 30-iteration block, 95% Wilson): vs Random 88% [85,90] (iterations 60-89) -> 93.5% [91,95] (270-299); vs Greedy 77% [73,80] -> 82% [79,85]. Both curves are nearly flat after iteration ~150.
Speed: self-play 22-26 s per iteration up to iteration ~90, then 35-50 s (mean ~44) to the end; training steps 3 s; total 3.3 h. Cause of the slowdown not found (no stall, no gaps; ablations on the same Mac were slow from the start, so it looks machine-wide). Not investigated further.

## Conclusion
Supported with limits: the net matches 200-simulation honest tree search after ~40,000 games, then plateaus. More of the same does not help. Caveats: one seed; matched at 200 sims only - tree search at 800 sims was +86 higher in exp 011 and was not re-tested against these later nets; evals vs Random/Greedy saturate and cannot show what happens above tree search.
