| row beats column | az-honest:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt:200:4 | fair:800:5:value | ppo:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter1300.pt | az-raw:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt | ppo:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter975.pt | greedy | random | avg |
|---|---|---|---|---|---|---|---|---|
| **az-honest:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt:200:4** | - | 59% | 62% | 66% | 67% | 94% | 98% | 74% |
| **fair:800:5:value** | 41% | - | 54% | 51% | 53% | 94% | 98% | 65% |
| **ppo:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter1300.pt** | 38% | 46% | - | 51% | 53% | 88% | 96% | 62% |
| **az-raw:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt** | 34% | 49% | 49% | - | 49% | 89% | 98% | 61% |
| **ppo:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter975.pt** | 33% | 47% | 47% | 51% | - | 88% | 96% | 60% |
| **greedy** | 6% | 6% | 12% | 11% | 12% | - | 58% | 17% |
| **random** | 2% | 2% | 4% | 2% | 4% | 42% | - | 10% |
