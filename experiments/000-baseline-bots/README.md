# 000-baseline-bots
Date: 2026-10-12   Code: no-git (folder copy, files dated 2026-02-25)

## Hypothesis
Establish reference win rates for Random / Greedy / pure-MCTS and check first-seat bias, so every later claim has a yardstick.

## Setup
`python scripts/evaluate.py <A> <B> --games N` (seat-balanced, game i uses seed i, Wilson 95% CI). Rules: 1v1 Advanced, 40 pts, no action rules.

## Result
| Matchup (A vs B) | Games | A win rate [95% CI] | Notes |
|---|---|---|---|
| greedy vs random | 2000 | 0.601 [0.579, 0.622] | avg score 35.7 vs 28.9 |
| random vs random | 2000 | 0.464 [0.442, 0.486] | seeds 0-1999 (looks like a fluke) |
| random vs random | 2000 | 0.507 [0.485, 0.529] | seeds 100000+ (replication, fine) |
| greedy vs greedy | 1000 | 0.524 [0.493, 0.555] | seat-0 wins 50.2% -> no first-player edge visible |
| mcts:50 AS SHIPPED vs greedy | 40 | 0/40 | avg score 6.5 vs 46.1 -> BUG (worse than random) |
| mcts:50 SIGN-FIXED vs greedy | 100 | 0.970 [0.915, 0.990] | avg score 46.4 vs 8.2 |
| mcts:50 SIGN-FIXED vs random | 60 | 0.983 [0.911, 0.997] | |

Bug: `MCTSBot` selection uses `q = child.value()` where the child's value is stored from the *child's own player's* perspective, so the root picks the move best for the opponent. One-line fix in `mctsbot_sign_fix.patch` (NOT applied to the repo; tested on a scratch copy).

## Conclusion
- Greedy is only a mild improvement over random: the game is luck-heavy or the heuristic is weak.
- The fixed pure-MCTS bot (50 sims, random rollouts) crushes both. BUT this search expands the TRUE state, so it sees the opponent's hand and the draw order. Its strength is inflated by that leak. See LEARNINGS L-004.
- Two seed blocks of random-vs-random disagreed by 4 pp, so the naive CI is optimistic: use 2+ seed blocks for effects under ~3 pp.
