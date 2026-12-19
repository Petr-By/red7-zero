# 002b-gauntlet-oracle
Date: 2026-10-12   Code: committed to Petr-By/red7 main right after the run

## Hypothesis
Merging the two cheating bots (repo `MCTSBot` and `UCTBot(mode="true")`) into one oracle bot must not change the ladder from exp 002.

## Setup
`MCTSBot` is now a thin wrapper around `UCTBot(mode="true")`, named `OracleMCTS(n=..)`; new spec alias `oracle:<sims>` in scripts/evaluate.py and the gauntlet. `python scripts/gauntlet.py --roster oracle:50,oracle:200,fair:200:5:value,greedy,random --out experiments/002b-gauntlet-oracle/gauntlet` (96 s, 60 games per pair, 300 for Random vs Greedy). Win rates are whole games to 40 points, not rounds. 58 tests pass.

## Result (row beats column)
| row beats column | oracle:200 | oracle:50 | fair:200:5:value | greedy | random | avg |
|---|---|---|---|---|---|---|
| **oracle:200** | - | 90% | 97% | 100% | 100% | 97% |
| **oracle:50** | 10% | - | 75% | 100% | 100% | 71% |
| **fair:200:5:value** | 3% | 25% | - | 93% | 95% | 54% |
| **greedy** | 0% | 0% | 7% | - | 62% | 17% |
| **random** | 0% | 0% | 5% | 38% | - | 11% |

## Conclusion
Same ladder as exp 002 (oracle:200 > oracle:50 > honest > Greedy > Random); every cell within sampling noise (n=60, CI about +-10 points; honest vs Greedy 83% -> 93%, MCTS200 vs MCTS50 82% -> 90%). The merge is safe. There is now ONE cheating reference bot, `oracle:`; honest yardstick stays `fair:200:5:value`. Old specs `mcts:` and `uct:` still work and mean the same thing.
