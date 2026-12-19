# 050-gumbel-3200-k8
Date: 2026-11-17   Code: a0dc391

## Hypothesis
Continuing the Gumbel net (exp 049, iteration 830) with cleaner self-play targets (3,200 sims over K=8 deals instead of 800 over K=2) makes it stronger than 360 at the play settings.

## Setup
Why: exp 049 (Gumbel from scratch, 800 sims K=2, 838 iterations / 167k games) stayed below 360 (checkpoints
750/790/830: 41/37/37% in 150 games at 800/4; 1,000-game match pending when this was set up). The Gumbel policy target
is built from the per-move values, and with K=2 those are averages over only 2 deals of the hidden cards, so the
targets are noisy. Decision (2026-11-17): continue with 3,200 sims over K=8 (400 per tree, same tree depth as 800/2
but 4x the deals), accepting ~4x slower self-play.
Job 094 (Mac, queued behind 093): `train.py --engine full --gumbel --init 049/net/ckpt_iter830.pt --sims 3200 --K 8
--value-lambda 0.25 --games-per-iter 200 --max-seconds 86400 --seed 10` (new run folder: fresh optimizer and buffer);
then pick.py (last / -40 / -80 checkpoints, 150 games each vs 360 at 800/4); then 1,000 games vs 360 at 1600/4
(final_1000.json) and 400 games vs 049 iteration 830 at 1600/4, both Gumbel (vs049_400.json).
Expected ~200 s per iteration -> ~430 iterations / ~86k games in 24 h; whole job ~27 h.

## Result
Training: 430 iterations, 86,000 games in 24 h (~205 s per iteration, 4.3x slower than 800/2); policy loss ~0.91 -> 0.90,
value loss ~0.12-0.13 (flat; not comparable to exp 049's losses, the targets differ).
Checkpoint pick (vs 360, 800 sims K=4, 150 games each): iter 350 47.3% [39.5, 55.3], 390 46.7%, 430 41.3% -> 350.
**Final (1,000 games, 1600 sims K=4): 050/350 + Gumbel vs 360 + PUCT: 38.0% [35.0, 41.0].** (exp 049/750: 36.1%.)
**vs its start (400 games, both Gumbel 1600/4): 050/350 vs 049/830: 52.7% [47.9, 57.6].**
The pick's 47% fell to 38% over 1,000 games: best-of-three on 150 games is biased upwards (winner's curse).
Whole job 96,770 s (~27 h).

## Conclusion
Not supported. 86k more games with 4x the deals per search moved the Gumbel net by ~2 points at most (not significant
either way) and it stays clearly below 360. Cleaner value estimates in the targets were not what held exp 049 back, or
the effect is far too slow to matter at our compute. Together with exp 049 (search-only on par): the Gumbel root is a
usable play-time search, but Gumbel training does not beat the PUCT recipe that produced 360. L-070.
