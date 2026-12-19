| row beats column | az-honest:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt:200:4 | ppo-search:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter1300.pt:200:4 | ppo-search:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter1300.pt:200:4:noshift | fair:800:5:value | ppo:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter1300.pt | az-raw:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt | greedy | random | avg |
|---|---|---|---|---|---|---|---|---|---|
| **az-honest:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt:200:4** | - | 58% | 62% | 59% | 62% | 66% | 94% | 98% | 71% |
| **ppo-search:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter1300.pt:200:4** | 42% | - | 50% | 56% | 58% | 61% | 90% | 97% | 65% |
| **ppo-search:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter1300.pt:200:4:noshift** | 38% | 50% | - | 49% | 58% | 58% | 92% | 95% | 63% |
| **fair:800:5:value** | 41% | 44% | 51% | - | 54% | 51% | 94% | 98% | 62% |
| **ppo:experiments/026-ppo-baseline/run_seed0_kl015/ckpt_iter1300.pt** | 38% | 42% | 42% | 46% | - | 51% | 88% | 96% | 58% |
| **az-raw:experiments/022-targets-3200/s3200k2_lam025/ckpt_iter120.pt** | 34% | 39% | 42% | 49% | 49% | - | 89% | 98% | 57% |
| **greedy** | 6% | 10% | 8% | 6% | 12% | 11% | - | 58% | 16% |
| **random** | 2% | 3% | 5% | 2% | 4% | 2% | 42% | - | 9% |
