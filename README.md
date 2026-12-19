# red7-zero

Self-play reinforcement learning with search for the two-player card game Red7, a game with a lot of hidden
information. The engine is AlphaZero-style: a residual network trained from its own games, guiding a Monte Carlo
tree search over sampled deals of the hidden cards, with a Gumbel root and a noise-aware final choice. The game
and search run in a Rust core, and training runs in Python.

This is a personal research project. Every result below comes with its experiment folder and a 95% interval.

## What makes Red7 hard

- **Most of the state is hidden.** You see your own hand and the table. The opponent's hand (up to 7 cards) and the
  deck order are unknown. Seeing the opponent's hand is worth +361 Elo [+337, +386] to the final engine, and seeing
  everything is worth a 98.6% win rate ([exp 068](experiments/068-hidden-information-worth)).
- **That information can't be inferred.** A network trained on 538k positions predicts the opponent's hand only
  2.7% better (in cross-entropy per card) than a uniform guess over unseen cards
  ([exp 045](experiments/045-belief-full-rules)). Belief modelling has almost nothing to work with, so the search has to
  average over guesses.
- **Search on sampled deals is biased.** Searching each guessed deal as if it were the truth ("determinization")
  leaks information into the tree and fuses strategies across deals. An early version that searched the true state
  scored 96–98% against an honest one at the same budget ([exp 001](experiments/001-info-leak)). Every search here
  is honest: hidden cards are re-dealt from the searcher's own information.
- **Rewards are noisy and delayed.** A game is about 6 rounds to 40 points, and card luck separates a move from the
  game result. With the game result as its only value target, AlphaZero did not learn at all in 2,000 games. Mixing
  in the round score difference fixed it ([exp 005](experiments/005-train-honest)).
- **The action rules make it tactical.** On the full rules (7/5/3/1 actions), search at play time adds about +200
  Elo over the raw network ([exp 029](experiments/029-full-rules-first-agents)).

## Method

1. **Rules engine** in Rust ([`r7core/`](r7core)): full two-player advanced rules with action rules, legal moves,
   observations, and honest re-dealing of hidden cards. It is exposed to Python with PyO3/maturin and is about 6.5×
   faster for self-play than the earlier Python engine ([exp 021](experiments/021-rust-core)).
2. **Network** ([`neural/`](neural)): a 256-wide, 6-block residual MLP with policy and value heads. Its input is
   what the player to move can see (458 numbers).
3. **Search** ([`r7core/src/search.rs`](r7core/src/search.rs)): PUCT over K sampled deals. At play time it uses a
   Gumbel root (sequential halving) and a *noise-aware* final choice. Each move's value gap to the best move is
   divided by its standard error across deals, so measured values override the network's prior only when the gap
   is larger than the deal-to-deal noise.
4. **Self-play training** ([`training/`](training), [`scripts/train.py`](scripts/train.py)): 800 simulations over
   2 deals per move. Policy targets are the search's visit shares. The value target is 0.75 × tanh(round score
   difference / 20) + 0.25 × game result.
5. **Baselines and probes**: honest tree search with random playouts, PPO without search
   ([`training/ppo.py`](training/ppo.py)), a cheating "oracle" as an upper reference, and exploiters trained only
   against the frozen engine ([`scripts/train_vs_frozen.py`](scripts/train_vs_frozen.py)).

[`docs/METHODS.md`](docs/METHODS.md) explains each component with diagrams. It was written during the
reduced-rules phase, so its numbers refer to that phase.

## Results

Strength is measured in complete games to 40 points, with seats balanced and the decision rule written before each
run. Ratings are Bradley–Terry Elo with random play fixed at 0, and they are comparable only within one ladder. The
full write-up is in [`docs/RESULTS.md`](docs/RESULTS.md), and every finding is in
[`docs/LEARNINGS.md`](docs/LEARNINGS.md).

**First full-rules ladder** (200 games per pair, [exp 029](experiments/029-full-rules-first-agents)):

| player | rating [95%] |
|---|---|
| AlphaZero network + 200-simulation search | **+1126** [+1037, +1226] |
| PPO network + 200-simulation search | +980 [+891, +1073] |
| tree search with random playouts, 3,200 simulations | +964 [+873, +1062] |
| AlphaZero network, no search | +928 [+841, +1022] |
| PPO network, no search | +855 [+766, +954] |

**Gains after that,** each from its own head-to-head match:

| change | Elo [95%] | games | exp |
|---|---|---|---|
| Gumbel root instead of choosing by visit count (same network and budget) | +22 [+12, +33] | 4,000 | [055](experiments/055-gumbel-root-h2h) |
| network C/400 (80k more self-play games) instead of iteration 360 | +26 [+15, +37] | 4,000 | [065](experiments/065-control-vs-360) |
| 6,400 simulations over 8 deals instead of 1,600 over 4 | +75 [+59, +90] | 2,000 | [069](experiments/069-budget-headroom) |
| 12,800 over 32 deals instead of 6,400 over 8 | +40 [+19, +62] | 1,000 | [071](experiments/071-deals-confirm) |

These add up to roughly +160 Elo, although they were not measured in a single match. The main lever at play time is
**the number of deals averaged at the root**. Depth per deal saturates at about 400 simulations.

**What didn't help** (each tested against a control): 3,200-simulation teacher targets, a 5× larger network, extra
inputs for out-of-play cards, a score head, Gumbel training from scratch, value-only refits, and lower learning
rates. Once a recipe plateaus, more self-play games don't help either: 18 more hours gave +1 Elo [−9, +12]
([exp 066](experiments/066-longer-training), [exp 067](experiments/067-plateau-causes)).

**Exploitability** ([exp 075](experiments/075-exploitability)):
- A PPO learner trained for 6 hours (3.6M games) only against the frozen network reaches 49.4% [46.3, 52.5]
  against it, the same as its self-play control.
- A copy of the engine trained for 12 hours only against the frozen engine scores 50.4% [48.2, 52.6].

Neither found a hole. This shows that the engine is at a local equilibrium of its own method class. It is **not**
evidence of near-optimal (Nash) play, because a weakness shared by the whole class would not be found by learners
inside it.

## Running it

Requirements: Python 3.10+, a Rust toolchain, and `pip install -r requirements.txt maturin`.

```bash
cd r7core && maturin develop --release && cd ..     # build the Rust core into the active venv
python -m pytest -q tests                           # rules, search and training tests

python scripts/play.py                              # play the engine in the terminal (checkpoints/c400.pt)
python scripts/play_web.py                          # ... or in the browser at localhost:8765
python scripts/play.py --bot azgz-search:checkpoints/c400.pt:12800:32:3   # strongest setting, ~1.6 s/move on an M-series Mac

# one head-to-head match between any two bot specs (see evaluation/full_play.py)
python scripts/h2h.py --a azgz-search:checkpoints/c400.pt:1600:4:3 --b rollout:3200:4 --games 200 --out runs/h2h.json

# self-play training on the full rules from scratch
python scripts/train.py --engine full --sims 800 --K 2 --value-mode mix --value-lambda 0.25 --out runs/az
```

`checkpoints/c400.pt` is the released network (C/400, 4 MB). Bot specs, scripts and experiment folders are
described in [`docs/RESULTS.md`](docs/RESULTS.md).

## Layout

```
r7core/        Rust core: rules (full.rs), search (search.rs), self-play (selfplay.rs), Python bindings (lib.rs)
game/ neural/ mcts/   Python rules (reduced variant), network, and the original Python search
training/      AlphaZero self-play driver, replay buffer, trainer, PPO
evaluation/    bots, matches, Bradley-Terry ratings
scripts/       train, play, h2h, gauntlet/ladder, exploiters, diagnostics
experiments/   one folder per experiment: question, decision rule, job script, result
docs/          METHODS (illustrated), RESULTS, LEARNINGS
```

## About the game

Red7 is a card game by Carl Chudyk and Chris Cieslik, published by Asmadi Games. This is an unofficial,
non-commercial implementation for research. It is not affiliated with or endorsed by the publisher, and it contains
no rule text or artwork from the game. To play the game itself, get a copy from the
publisher.

Code is licensed under Apache 2.0 ([LICENSE](LICENSE)).
