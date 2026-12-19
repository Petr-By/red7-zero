# 003-mac-benchmark
Date: 2026-10-12   Code: tools/run_bench_mac.sh -> scripts/bench_selfplay.py

## Hypothesis
The user's MacBook (Apple M5, 24 GB, 10 cores) is enough to train the Red7 AlphaZero network without renting compute.

## Setup
`bash tools/run_bench_mac.sh` (creates a venv, installs torch 2.14.1, Python 3.14.3). Untrained network (1.22 M parameters), 50 sims/move, 8 self-play games, single process, current `mcts/search.py` (leaky true-state search, one network call per simulation).

## Result (bench.json)
| item | value |
|---|---|
| forward, batch 1 | CPU 0.13 ms, MPS (GPU) 0.79 ms |
| forward, batch 512 | CPU 2.04 ms, MPS 1.11 ms |
| training step, batch 256 | CPU 7.6 ms, MPS 6.6 ms |
| self-play game (50 sims) | ~0.2 s, 10-22 moves, ~12 ms/move |
| estimate | ~18,500 games/h on 1 process; ~148,000 games/h with 8 workers (optimistic, linear scaling assumed) |

For comparison the 4-core Linux sandbox: 0.5 s/game, ~7,000 games/h/process.

## Conclusion
Compute is not the bottleneck for Red7. CPU is as good as the GPU for the search (batch 1); the GPU only helps for large batches (training, batched search). Caveats: untrained network gives short games, 50 sims is low (AlphaZero uses 200-800), and the honest (hidden-card-aware) search will cost more per move. At 400 sims expect roughly 8x slower: ~2,000+ games/h/process. Estimates, not measured.
