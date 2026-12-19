# 017-strong-search - stronger search in self-play (B-021)
Date: 2026-10-15   Code: 14a7665   (job 033; rated in experiments/018-ladder2)

## Hypothesis
The long run (exp 015) plateaued at the strength of the 200-simulation search that generates its targets. If the targets come from a stronger search (800 simulations, K=2 worlds = 400 per world), the net should end above that level at equal game count.

## Setup
Exp 008 config except `--sims 800 --K 2`: 60 iterations x 200 games (12,000 games), 400 gradient steps, lr 1e-3, net 256x6, value target 'mix' lambda 0.5, seed 0 (config.json, metrics.jsonl in s800k2/; checkpoints stay on the Mac). Self-play 66-77 s per iteration (about 3.3x the 200-sim cost, not 4x: the fast engine's batching amortises part of it), 87 minutes in total.

## Result
Rating (exp 018 ladder, 120 games per pair, Random = 0): net played at 200 sims K=4 **+426** [+395, +457]; the same net at 800 sims K=2 +417 [+389, +452]; honest tree search `fair:200:5:value` +374 [+347, +410]; long-run net of exp 015 at iteration 200 (40,000 games) +366 [+333, +399]; baseline at 12,000 games (iteration 60, two seeds) +298 / +298. Head to head (120 games): strong-search net (200:4) beats tree search 58%, the 40k-game long-run net 59%, the 12k-game baseline 71% (both seeds). Playing it at 800:2 instead of 200:4 does not add anything (50% head to head).
Evals during training (iterations 40-60, 500 games each): vs Random 91% [88,93], vs Greedy 87% [84,89]; baseline 86% and 75%.

## Conclusion
Supported, single seed. Targets from a stronger search lift the net well above the 200-sim level, at the same number of games and about 3.3x the self-play cost per game: +128 rating over the 12k-game baseline and +52 over honest tree search at 200 sims; it passes the 60k-game plateau of the old setup after one fifth of the games. This is the AlphaZero logic (the search improves the policy, the net absorbs it) working in the hidden-information setting too. Caveats: one seed; the ladder is 120 games per pair (interval about +-30); tree search with 800 simulations (+482 in the exp 011 ladder, a different roster) was not in this ladder, so whether the net now beats it is not shown; no long run yet: whether the gain keeps growing with more games or plateaus again at a new level is the next question.
