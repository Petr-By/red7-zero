# 021-rust-core - Rust self-play core: speed and equivalence
Date: 2026-10-15   Code: a746778 (+ test change: the game-level test now uses 120 games)   (jobs 047 probe, 048 install/build/bench, 049 equivalence; cloud benchmarks)

## Hypotheses
(1) A compiled core removes most of the Python cost of self-play (search + rules were ~70% of an iteration). (2) It is the same algorithm: nets trained with it are as strong as nets trained with the Python engine.

## What was built
`r7core/` (Rust, pyo3 + maturin): rules (u64 card sets), honest PIMC search (K sampled worlds, PUCT, Dirichlet root noise, lazy states) as a resumable state machine, and a lockstep self-play engine that batches network requests across games. The network stays numpy (FastNet) and Python answers batched requests. Wired in as `scripts/train.py --engine rust` and bot kind `azr-honest:<ckpt>:<sims>:<K>` in `scripts/evaluate.py` (edits to existing scripts; `--engine fast` unchanged). The Action-rules variant is not implemented in Rust.
Mac setup (2026-10-15): Rust 1.99.1 installed with rustup (minimal profile, ~/.cargo), maturin in the venv, `maturin develop --release`. Before install the Mac had no cargo/rustc (toolchain.txt).

## Speed
Cloud (2 cores, untrained net): search + rules ~6% of the time, the numpy network forward 94%; 5-9x faster than Python overall.
Mac (M5, 8 procs, 800 sims, K=2, 200 games per iteration, untrained net, 3 iterations per setting; self-play seconds per iteration, first iteration includes warm-up): 8 procs x 25 games per batch 10-13 s; 8 procs x 12: 12-16 s; 5 procs x 40: 10-13 s. Python engine, same settings: 71-77 s. In the 60-iteration run below: self-play 11.6 s per iteration on average (9.8-13.3), whole run 1,187 s (19.8 min) including evaluations, against 87-92 min for the Python runs of exp 017: 6.5x in self-play, ~4.5x in wall time (training 3 s and eval now matter). A 200-iteration run of this setup would take about 1 h instead of 3.5 h.
The remaining cost is the network forward (batch size 25-40 per process); next levers: bigger batches or a shared inference process, GPU/MPS or Accelerate, playout-cap randomisation.

## Equivalence
Rules: 5 tests (random games, legal move sets, step, obs, determinization) pass in the cloud and on the Mac. Search: the distribution test (total variation Python vs Rust within Python-vs-Python noise) passes. Game statistics, 800 games each at 50 sims, K=4, untrained net: positions per game 55.2 +- 0.5 (Rust) vs 55.6 +- 0.5 (Python), mean |value target| 0.589 vs 0.584, forfeit mass 0.157 vs 0.157 (the 4% length gap seen at 300 games was noise). The 40-game version of the game-level test failed twice (0.086 / 0.088 vs threshold 0.08, same numbers cloud and Mac, seeds are fixed); it now uses 120 games and passes (100 s).
Training equivalence (job 049): the exp 017 setup (800 sims, K=2, lambda 0.5, seed 0, 60 iterations) trained with `--engine rust`, rated next to its Python-trained twin. One ladder, 120 games per pair, nets played with both bot implementations:
| player | rating (Random = 0) |
|---|---|
| honest tree search, 800 sims | +501 [+462, +549] |
| Rust-trained net, played by Rust bot (azr) | +453 [+416, +496] |
| Rust-trained net, played by Python bot (az) | +451 [+409, +491] |
| Python-trained net (exp 017 iteration 60), Python bot | +432 [+395, +476] |
| Python-trained net, Rust bot | +418 [+378, +461] |
| honest tree search, 200 sims | +404 [+367, +441] |
| Greedy | +68 |
Head to head, Rust-trained vs Python-trained: 54% / 52% / 54% / 50% across the four bot pairings (120 games each; none different from 50%). Tree search 800 beats the Rust-trained net 59% (Rust bot) / 52% (Python bot). Training curves: vs Random / vs Greedy at iterations 10, 30, 60: Rust 84/77, 93/86, 97/86 (%), Python 85/75, 92/86, 91/89; forfeit mass 0.18 -> 0.157 in both.

## Conclusion
(1) Holds: self-play is 6.5x faster at 800 sims on the Mac (4.5x in wall time per iteration with eval). (2) Holds within the resolution of this ladder: the Rust-trained net is level with the Python-trained twin (+451 vs +432, difference inside the intervals; head to head 50-54%), and the two bot implementations rate the same net within 15 points. One seed per engine; differences below ~40 points are not trustworthy (L-032). It does not show the engines are bit-identical (random streams differ), only that learning and play are equivalent in strength.
