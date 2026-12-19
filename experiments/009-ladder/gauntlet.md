| row beats column | oracle:200 | fair:200:5:value | az-honest:experiments/006-scale-search/seed1/ckpt_iter060.pt:200:4 | az-honest:experiments/008-fast-replay/seed0/ckpt_iter060.pt:200:4 | az-honest:experiments/008-fast-replay/seed0/ckpt_iter040.pt:200:4 | az-honest:experiments/008-fast-replay/seed0/ckpt_iter020.pt:200:4 | greedy | az-honest:experiments/008-fast-replay/seed0/ckpt_iter000.pt:200:4 | random | avg |
|---|---|---|---|---|---|---|---|---|---|---|
| **oracle:200** | - | 96% | 98% | 99% | 100% | 99% | 100% | 100% | 100% | 99% |
| **fair:200:5:value** | 4% | - | 59% | 58% | 54% | 70% | 86% | 95% | 93% | 65% |
| **az-honest:experiments/006-scale-search/seed1/ckpt_iter060.pt:200:4** | 2% | 41% | - | 55% | 58% | 70% | 77% | 79% | 85% | 58% |
| **az-honest:experiments/008-fast-replay/seed0/ckpt_iter060.pt:200:4** | 1% | 42% | 45% | - | 65% | 68% | 74% | 80% | 87% | 58% |
| **az-honest:experiments/008-fast-replay/seed0/ckpt_iter040.pt:200:4** | 0% | 46% | 42% | 35% | - | 58% | 74% | 78% | 81% | 52% |
| **az-honest:experiments/008-fast-replay/seed0/ckpt_iter020.pt:200:4** | 1% | 30% | 30% | 32% | 42% | - | 71% | 76% | 75% | 45% |
| **greedy** | 0% | 14% | 23% | 26% | 26% | 29% | - | 49% | 58% | 28% |
| **az-honest:experiments/008-fast-replay/seed0/ckpt_iter000.pt:200:4** | 0% | 5% | 21% | 20% | 22% | 24% | 51% | - | 41% | 23% |
| **random** | 0% | 7% | 15% | 13% | 19% | 25% | 42% | 59% | - | 22% |
