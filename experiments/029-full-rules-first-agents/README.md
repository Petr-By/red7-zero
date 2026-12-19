# 029-full-rules-first-agents
Date: 2026-10-17   Code: 33c706b

## Hypothesis
First agents on the full rules (actions on): PPO (no search) and AlphaZero (800-sim honest search, K=2, lambda 0.25) trained ~2 h each on the Mac, rated against honest tree search with random playouts (200/800/3200 sims) and each other, raw and with 200-sim search.

## Setup
Mac job 066 (`logs/066-exp029-full-rules.sh`), 8,072 s total. Both trained in parallel for ~117 min (seed 0):
- PPO: `train_ppo.py --rules full`, target KL 0.015, 1,136 iterations, 351k games. Checkpoint 1125 rated.
- AlphaZero: `train.py --engine full`, 800 sims, K=2, value lambda 0.25, 200 games per iteration, 115 iterations,
  23,000 games (~47 s self-play per iteration while sharing the Mac with PPO). Checkpoint 110 rated.
  Note: ~125 positions per game (a turn is several decisions), so the 100k-position replay buffer holds only the
  last ~4 iterations (was ~9 on the old rules).
Ladder: 8 players, 200 games per pair (`ladder/`); search bots use 200 sims, K=4; `rollout:<sims>:4` = honest tree
search with random playouts (no network).

## Result
| player (full rules) | rating [95%] | avg win rate |
|---|---|---|
| AlphaZero net + 200-sim search | **+1126** [+1037, +1226] | 82% |
| PPO net + 200-sim search | +980 [+891, +1073] | 65% |
| tree search, random playouts, 3,200 sims | +964 [+873, +1062] | 63% |
| AlphaZero net, no search | +928 [+841, +1022] | 58% |
| tree search, random playouts, 800 sims | +887 [+791, +983] | 53% |
| PPO net, no search | +855 [+766, +954] | 49% |
| tree search, random playouts, 200 sims | +671 | 29% |
| Random | 0 | 1% |

Head to head (200 games): AlphaZero + search beats tree search 3,200 72%, PPO + search 73%, its own raw policy 73%.
Raw AlphaZero vs raw PPO 61%; raw AlphaZero vs tree search 3,200 46%. Ratings are much larger than on the old rules
because Random is far weaker here (it wins 0-2% even against tree search 200); compare players, not numbers across
rule sets. Learning curves (100-200 games per point): AlphaZero vs tree search 800 76% at iteration 10, 82-93%
from iteration 20 on (flat-ish, noisy); PPO vs tree search 800 19% -> 46% by ~250k games, then flat.

## Conclusion
Supported. On the full rules AlphaZero (search in training AND at play time) is clearly the best agent after 2 hours,
beating plain tree search with 4x more simulations 72%. Unlike the old rules, the AlphaZero net's raw policy is
better than PPO's (61% head to head) and search adds a lot (+200 rating, 73% vs its own raw policy): the action rules
make the game more tactical. AlphaZero had not clearly plateaued at 23k games; PPO flattened at ~250k games.
Next: longer AlphaZero run (and 3,200 sims). See L-046.
