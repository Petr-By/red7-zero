# 026-ppo-baseline
Date: 2026-10-16   Code: 5ad1373

## Hypothesis
A model-free policy-gradient learner (PPO self-play, no tree search, same inputs) can approach the AlphaZero nets (+565). If it lands near them, search is not pulling its weight in Red7; if far below, search matters and the next step is better search (belief network, B-034).

## Setup
Code: training/ppo.py, scripts/train_ppo.py, evaluation/ppo_bot.py (`ppo:<ckpt>` in scripts/evaluate.py), tests/test_ppo.py.
Method: Proximal Policy Optimization (clipped policy-gradient) self-play. Both seats = current policy, moves sampled
from the policy, no tree search at any time. Same 208-number honest input as the AlphaZero net. Network: 256 wide,
4 residual blocks with LayerNorm (no BatchNorm), policy over the 2,500 move slots, unbounded value head.
Reward 'shaped' (lam 0.25): (1 - lam) x change of tanh(score difference / 20) at every round end + lam x (+1/-1) at
game end, so a game's total reward equals the AlphaZero 'mix' target with lambda 0.25 (potential-based shaping).
Advantages: generalized advantage estimation (gamma 1, 0.95) on each player's own decision chain.
Defaults: 32,768 decisions (~700 games) per iteration, 4 epochs, minibatch 2,048, clip 0.2, entropy bonus 0.01,
learning rate 3e-4, gradient-norm clip 0.5.
Run: Mac job 061 (tools/queue/061-exp026-ppo.sh): seed 0, ~110 min, then a 6-player ladder (Random, Greedy,
tree search 800, best AlphaZero net exp 022 iteration 120, PPO middle and last checkpoint), 300 games per pair.
Cloud smoke test (4 cores): ~4,000 decisions/s self-play, ~17 s per 20,000-decision update.
Untrained policy (uniform over legal moves) beats Random 90% in 40 games: playing a random LEGAL card is already
better than RandomBot (which forfeits as often as it plays), so the PPO start line is not Random level.

## Result (2026-10-17, jobs 061 + 062 both finished: EXIT=0, 7,210 s and 4,201 s)
Both runs are seed 0. Plot: `learning_and_ratings.png`. Raw: `run_seed0*/metrics.jsonl`, `ladder/`, `ladder2/`, `logs/` (checkpoints stay on the Mac, not in git).

| run | training time | iterations | self-play games | KL per update | entropy at end |
|---|---|---|---|---|---|
| default (job 061) | 110 min | 1,675 | 1,181,637 | rose to ~0.08 | 0.74 |
| KL-limited 0.015 (job 062) | 60 min | 1,320 | 876,539 | ~0.02 (early stop, ~2 of 4 epochs) | 0.77 |

Ratings (Random = 0, 95% interval; 300 games per pair; 6 players per ladder):

| player | ladder 1 (job 061) | ladder 2 (job 062) |
|---|---|---|
| best AlphaZero net, exp 022 iteration 120, 200-sim search K=4 | +576 [+539, +612] | +583 [+553, +627] |
| honest tree search 800 (`fair:800:5:value`) | +531 [+499, +563] | +519 [+492, +554] |
| PPO KL-limited, iteration 975 (646k games, 44 min) | - | **+473** [+438, +506] |
| PPO default, iteration 1675 (1.18M games, 110 min) | +418 [+385, +448] | - |
| PPO default, iteration 975 (687k games, 64 min) | +394 [+364, +421] | +391 [+357, +422] |
| Greedy | +68 | +65 |

Head to head (PPO side's win rate, Wilson 95% interval, 300 games):
- PPO KL-limited 975 vs AlphaZero net: 33.0% [27.9, 38.5]; vs tree search 800: 47.0% [41.4, 52.7] (level); vs PPO default 975: 60.7% [55.0, 66.0]; vs Greedy 88.3%; vs Random 95.7%.
- PPO default 1675 vs AlphaZero net: 31.3% [26.3, 36.8]; vs tree search 800: 33.7% [28.6, 39.2]; vs PPO default 975: 52.3% [46.7, 57.9] (no clear gain from the second hour).
- Learning curve (greedy move, 200 games per point): default 87% / 66% vs Random / Greedy untrained, ~92% / ~80% after 200k games, ~93% / ~83% at the end (flat from ~400k games). KL-limited: ~95% / ~85% after 300k games, ~96% / ~88% at the end; above the default run at every point. AlphaZero net and tree search 800 score 98% / 94% against the same bots.

Notes and caveats:
- The KL-limited run beat the default one clearly (same iteration, ~same games): +82 rating, 61% head to head. Default PPO updates were too large (KL ~0.086, ~29% of moves clipped over the last 200 iterations; KL-limited: ~0.019, ~15%, 2.0 of 4 epochs on average).
- Checkpoint-selection quirk in both queue scripts: `ls | sort | tail -1` sorts names as text, so "ckpt_iter975" counts as the last checkpoint. Ladder 1 still got the real last (1675) as "MID"; ladder 2 compared both runs at iteration 975 (a fair equal-iteration comparison), but the KL run's final checkpoint (iteration 1300) was NOT rated. Use `sort -V` next time.
- Pairs shared by the two ladders give identical results (same game seeds), so ladder 2 is not an independent repeat of ladder 1.
- The AlphaZero row plays WITH 200-sim search at test time; PPO plays its raw policy. So the gap mixes "search during training" and "search at play time". The raw AlphaZero policy (no search) was not rated (no bot spec for it yet).
- Cost: PPO reaches +473 in 44 min of self-play on the M5 (~650k games, ~15k games/min). The AlphaZero net needed 24,000 games of 3,200-sim self-play (~2.5 h with the Rust core).
- One seed per variant.

## Conclusion
Partly supported, leaning "search matters, but less than expected". A model-free learner with no search at any time reaches the level of honest tree search with 800 simulations (+473 vs +519, 47% head to head) in 44 minutes, but stays ~110 rating points below the best AlphaZero net, which wins 67% against it. Search pulls real weight (about two-thirds of games between the two best agents), yet the no-search policy is far closer than the hypothesis' "far below" case, and PPO is barely tuned (one KL setting moved it +82; final KL checkpoint unrated; one seed).
What it changes: (1) PPO is now the cheapest way to get a strong policy (about 30x the AlphaZero game rate), useful as a fast learner for the exploiter test (B-032) and as a policy prior for a belief-network search (B-034). (2) Before concluding about search, rate the raw AlphaZero policy (no search) and the final KL-limited checkpoint, and run a second seed.
See L-039.

## Follow-up: ladder 3 (job 063, 2026-10-17, 11 min)
Question: is the gap between PPO and the AlphaZero net learning, or search at play time? Added `az-raw:<ckpt>`
(the AlphaZero net's policy head alone, most likely legal move, no search) and the final KL-limited PPO checkpoint.
7 players, 300 games per pair (`ladder3/`, log in `logs/`).

| player | rating [95%] |
|---|---|
| AlphaZero net exp 022 it.120, WITH 200-sim search (K=4) | +589 [+559, +625] |
| honest tree search 800 | +515 [+487, +550] |
| PPO KL-limited, iteration 1300 (877k games, 60 min) | +492 [+464, +525] |
| SAME AlphaZero net, NO search (raw policy) | +486 [+459, +522] |
| PPO KL-limited, iteration 975 | +479 [+453, +509] |
| Greedy | +69 |

Head to head (300 games): AlphaZero raw policy vs PPO 1300: 49% [44, 55]; vs PPO 975: 49% [43, 54].
AlphaZero with search vs its own raw policy: 66% [60, 71]; vs PPO 1300: 62% [57, 68]. Tree search 800 vs raw
AlphaZero: 51%; vs PPO 1300: 54% [48, 59]. PPO 1300 vs 975: 53% (no clear gain from the last 16 min).

**Conclusion of the follow-up:** the two learners produced equally strong instincts. With no search, the AlphaZero
policy (24k games of 3,200-sim self-play, ~2.5 h) and the PPO policy (~650-880k cheap games, 44-60 min) are level
(49% head to head, +486 vs +479/+492). The whole ~100-point gap is search AT PLAY TIME (200 sims, K=4: +103 over the
raw policy, 66% head to head). So PPO is a cheaper way to train the same instinct, and the natural next test is
PPO policy + search at play time (B-040).

## Follow-up: ladder 4, PPO + search at play time (job 064, 2026-10-17, 19 min)
B-040: the PPO net (KL-limited, iteration 1300) inside the same honest Rust search as the AlphaZero bot
(`ppo-search:<ckpt>:200:4`, evaluation/ppo_bot.PPOSearchBot, numpy forward pass FastPPO). Leaf value =
PPO value + 0.75 x tanh(current score difference / 20) to put it on the search's score-difference scale; `noshift`
passes the raw PPO value. 8 players, 300 games per pair (`ladder4/`, log in `logs/`).

| player | rating [95%] |
|---|---|
| AlphaZero net, with 200-sim search K=4 | +586 [+560, +617] |
| **PPO net, with 200-sim search K=4** | **+535** [+504, +565] |
| PPO net with search, value not converted | +520 [+494, +553] |
| honest tree search 800 | +512 [+486, +542] |
| PPO raw policy (no search) | +481 [+451, +511] |
| AlphaZero raw policy (no search) | +477 [+451, +509] |
| Greedy | +70 |

Head to head (300 games, row side's win rate): PPO + search vs raw PPO 58% [52, 63]; AlphaZero + search vs raw
AlphaZero 66% [60, 71]; AlphaZero + search vs PPO + search 58% [52, 63]; PPO + search vs tree search 800 56%
[51, 62]; PPO + search vs raw AlphaZero 61% [55, 66]; value converted vs not 50%.

**Conclusion:** search at play time lifts PPO, but only about half as much as it lifts the AlphaZero net
(+54 vs +109 rating; 58% vs 66% against the own raw policy), so PPO + search stays ~50 below AlphaZero + search
(42% head to head). The value conversion does not matter (50%). The raw policies are equal (ladders 3 and 4), so the
difference is in how well each net works INSIDE a search. Plausible reasons (untested): AlphaZero's policy was
trained to match search visit counts and its value to the search's own scale, so both are calibrated as search
inputs; PPO's policy is sharp (entropy ~0.77 at the end) and its value predicts a noisy shaped return. Candidate fixes:
train PPO's value head on the AlphaZero value target, soften PPO priors (temperature) or tune c_puct, or use PPO as a
cheap warm start for AlphaZero training.
