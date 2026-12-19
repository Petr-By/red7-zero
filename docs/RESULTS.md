# Results

Every number comes from complete games to 40 points, with seats balanced and Wilson 95% intervals for win rates.
Elo values are Bradley–Terry ratings with random play fixed at 0, and they can be compared only within one ladder.
The decision rule for each experiment was written into its README before the run. "No gain" means no gain larger
than the match could detect (about ±50 Elo for 200-game ladders, ±15 Elo for 4,000-game matches).

Engine names used below:
- **360**: the full-rules AlphaZero network after 360 iterations (exp 029).
- **C/400**: 360 plus 80,000 more self-play games. This is the released network, `checkpoints/c400.pt`.
- Search budgets are written as *simulations over deals*. For example, 1,600/4 means 1,600 simulations split over 4
  sampled deals of the hidden cards.

## Phase 1: reduced rules (exps 000–028)

This phase used the advanced draw rule without the action rules. It was used to build and debug the pipeline.

| finding | evidence |
|---|---|
| A search that expands the true state leaks hidden cards: it beats the honest search 96–98% at equal budget | [001](../experiments/001-info-leak) |
| Value target "game result only" does not learn in 2,000 games. The round-score/game mix does (45% → 71% vs random) | [005](../experiments/005-train-honest) |
| The network plateaus at the strength of the search that generates its targets | [015](../experiments/015-long-run), [020](../experiments/020-ladder4) |
| Teacher search 200 → 800 simulations: about +100. 800 → 3,200: about +60. 3,200 → 12,800: about 0 | [017](../experiments/017-strong-search)–[025](../experiments/025-targets-12800) |
| Value mix λ 0.25 beats 0.5 by +30 to +50 (2 seeds). 0.75 is clearly worse | [013](../experiments/013-ablations), [018](../experiments/018-ladder2) |
| Rust core: self-play 6.5× faster, with the same learning curve | [021](../experiments/021-rust-core) |
| PPO without search learns a raw policy as strong as AlphaZero's raw policy. AlphaZero gains more from search at play time | [026](../experiments/026-ppo-baseline) |
| The public history of a round predicts the opponent's hand only 1.9% better than uniform | [028](../experiments/028-belief-test) |

## Phase 2: full rules (exps 029–075)

### Baseline ladder, [exp 029](../experiments/029-full-rules-first-agents) (200 games per pair)

| player | rating [95%] |
|---|---|
| AlphaZero network + 200-simulation search | **+1126** [+1037, +1226] |
| PPO network + 200-simulation search | +980 [+891, +1073] |
| tree search, random playouts, 3,200 simulations | +964 [+873, +1062] |
| AlphaZero network, no search | +928 [+841, +1022] |
| tree search, random playouts, 800 simulations | +887 [+791, +983] |
| PPO network, no search | +855 [+766, +954] |

Head to head, AlphaZero + search beats 3,200-simulation tree search 72%, PPO + search 73%, and its own raw policy 73%.

### Search at play time, [exp 032](../experiments/032-search-scaling) (network 360, 4 deals)

Ratings were raw policy +936, 50 simulations +997, 200 +1062, 800 +1154 and 3,200 +1190. Tree search with 3,200
random playouts was +893, below the raw network. At a fixed 4 deals, returns fade above 800 simulations.
[Exp 069](../experiments/069-budget-headroom) later showed that this was a property of the 4 deals, not of the
search (see below).

### Training levers that did not move strength (each against a control)

| change | result | exp |
|---|---|---|
| 3,200-simulation targets, warm start, 8 h | 49–53% vs start | [033](../experiments/033-strong-targets) |
| out-of-play cards added to the input | 44–49% vs start | [035](../experiments/035-out-of-play-inputs) |
| 512×8 network (5×), 8 h from scratch | far weaker at equal time | [036](../experiments/036-bigger-network) |
| value λ 0.6 from scratch | far weaker than λ 0.25 | [048](../experiments/048-lambda-from-scratch) |
| Gumbel AlphaZero training from scratch, 12 h | 36.1% [33.2, 39.1] vs 360 | [049](../experiments/049-gumbel-from-scratch) |
| score head next to the value | 48.5% [45.4, 51.6] vs control | [051](../experiments/051-score-head) |
| 18 h more self-play after C/400 | +1 Elo [−9, +12] | [066](../experiments/066-longer-training) |
| lower learning rate with more reuse, 2× teacher, grown network | −22, 0, −10 Elo | [067](../experiments/067-plateau-causes) |

### Measured gains to the final engine (each from its own head-to-head match)

| change | win rate [95%] | Elo [95%] | games | exp |
|---|---|---|---|---|
| Gumbel root (sequential halving) instead of choosing by visit count | 53.2% [51.7, 54.8] | +22 [+12, +33] | 4,000 | [055](../experiments/055-gumbel-root-h2h) |
| network C/400 instead of 360, same search | 53.8% [52.2, 55.3] | +26 [+15, +37] | 4,000 | [065](../experiments/065-control-vs-360) |
| 6,400 simulations over 8 deals instead of 1,600 over 4 | 60.6% [58.4, 62.7] | +75 [+59, +90] | 2,000 | [069](../experiments/069-budget-headroom) |
| the same 6,400 over 4 deals (control for the line above) | 52.9% [50.7, 55.0] | +20 [+5, +35] | 2,000 | [069](../experiments/069-budget-headroom) |
| 12,800 over 32 deals instead of 6,400 over 8 | 55.8% [52.7, 58.9] | +40 [+19, +62] | 1,000 | [071](../experiments/071-deals-confirm) |

In total this is roughly +160 Elo, chained and not measured in one match. The number of deals is the lever, and depth
per deal saturates at about 400 simulations. The final engine is
`azgz-search:checkpoints/c400.pt:12800:32:3`, which takes about 1.6 s per decision on an Apple M5.

### Hidden information, [exp 068](../experiments/068-hidden-information-worth) and [exp 045](../experiments/045-belief-full-rules)

The engine was played against itself, with one side given extra information (2,000 games per variant):

| extra information | win rate [95%] | Elo |
|---|---|---|
| sees the opponent's whole hand (deck still unknown) | 88.9% [87.4, 90.2] | +361 [+337, +386] |
| sees everything | 98.6% [98.0, 99.0] | |
| sees about 2 of the opponent's 7 cards | 57.5% [55.3, 59.6] | +52 [+37, +68] |

The public history of a round barely predicts the opponent's hand. The best learned predictor is 2.7% better than
uniform in cross-entropy per card (538k positions). Most of that information cannot be inferred, so the search must
average over deals.

### Exploitability, [exp 075](../experiments/075-exploitability)

| exploiter | training | result against the frozen engine |
|---|---|---|
| PPO, no search, trained only against C/400's raw policy | 6 h, 3.6M games | 49.4% [46.3, 52.5] vs the raw policy (self-play control: 48.0%) |
| the same, against C/400 with 1,600/4 search | | 4.1% (control 8.5%) |
| copy of C/400 with the same search, trained only against the frozen engine | 12 h, 66,600 games | 50.4% [48.2, 52.6] = +3 Elo [−12, +18] |

By the rule written before the run, no exploit was found. This bounds what learners of the engine's own class can
find. It is not evidence of near-Nash play: a weakness shared by the whole class (network, open-deal search,
learning from its own games) would not be found from inside it. Single-tree search over information sets and
belief-state or Nash-targeting methods are the natural next step.

## Bot specs (`evaluation/full_play.py`)

| spec | meaning |
|---|---|
| `random` | uniform legal move |
| `rollout:<sims>:<K>` | honest tree search, random playouts, no network |
| `ppo:<ckpt>` / `ppo-search:<ckpt>:<sims>:<K>` | PPO policy, raw or inside the honest search |
| `az:<ckpt>` / `az-search:<ckpt>:<sims>:<K>` | AlphaZero network, raw or with PUCT search |
| `azg-search:<ckpt>:<sims>:<K>` | Gumbel root |
| `azgz-search:<ckpt>:<sims>:<K>:<lambda>` | Gumbel root with noise-aware final choice (the engine; lambda 3) |
| `azgzp-search`, `azgzx-search` | measurement only: search that peeks at some or all hidden cards |

## Experiments in this repository

Experiments are numbered in the order they were run. Gaps are experiments about private tooling or data, and they
are not included here. Each folder has a README with the question, the setup, the rule written before the run, and
the result. Large artefacts such as checkpoints, replay buffers and full logs are not included.
