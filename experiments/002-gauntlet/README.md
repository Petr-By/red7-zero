# 002-gauntlet
Date: 2026-10-12   Code: committed to Petr-By/red7 main right after the run

## Hypothesis
A fixed round-robin of Random, Greedy, the (now fixed) pure-MCTS bot at 50/200 sims and the honest search gives yardsticks with confidence intervals for every later training claim.

## Setup
`python scripts/gauntlet.py --games 60 --out experiments/002-gauntlet` (new script, 4 processes, 127 s). Pairs seat-balanced, 60 games per pair (300 for Random vs Greedy). Applied the MCTSBot sign fix to `evaluation/bots.py` first (see exp 000 patch), added `tests/test_mctsbot_fix.py`; 58 tests pass. MCTSBot rollouts use the global RNG, so runs are only reproducible up to that (seeded per pair).

## Result (row beats column)
| row beats column | mcts:200 | mcts:50 | fair:200:5:value | greedy | random | avg |
|---|---|---|---|---|---|---|
| **mcts:200** | - | 82% | 98% | 100% | 100% | 95% |
| **mcts:50** | 18% | - | 83% | 100% | 100% | 75% |
| **fair:200:5:value** | 2% | 17% | - | 83% | 92% | 48% |
| **greedy** | 0% | 0% | 17% | - | 58% | 19% |
| **random** | 0% | 0% | 8% | 42% | - | 13% |

Pair detail with CIs: `gauntlet.json`. After the fix: mcts:50 vs Greedy 39/40 (before: 0/40).

## Conclusion
- A clean ladder: MCTS200 > MCTS50 > honest(200, K=5) > Greedy > Random. More simulations help pure MCTS a lot (MCTS200 beats MCTS50 82%).
- MCTS50 beats the honest 200-sim search 83% and MCTS200 beats it 98%: this is the information leak (exp 001) showing up again, so `mcts:` bots are NOT fair yardsticks for an agent that is supposed to play honestly. Use `fair:200:5:value` as the honest yardstick and the `mcts:` bots only as a reference ceiling.
- Greedy vs Random is only 58% (n=300): the Greedy heuristic is a weak yardstick.
- Next time an AZ agent exists: add `az:<checkpoint>:<sims>` to `--roster` and read its row.
