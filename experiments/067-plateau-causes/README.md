# Exp 067 - what limits the plateau? three candidates (2026-11-26)
## Question
Exp 066: the unchanged recipe plateaus soon after C/400 (C/1780 vs C/400: +1 Elo [-9, +12]). Plan: check all three
candidate limits. Baseline for every arm: B0 = experiments/066-longer-training/C/ckpt_iter1780.pt.
## Arms (each: copy of the exp 066 run at iteration 1784, resumed 6 h, then last checkpoint vs B0, 4,000 games,
both `azgz-search:<ckpt>:1600:4:3`)
- N (training noise): `--lr 1e-4 --lr-final 1e-4 --grad-steps 600` (learning rate a third; each position sampled
  about 4 times instead of 1.4). On resume `--lr` alone is ignored (optimizer state is restored); with --lr-final
  equal to --lr the cosine schedule is the constant 1e-4. Seed of the match: 7.
- T (teacher strength): `--sims 1600 --K 4` in self-play (the play budget; twice the cost per game, so about half
  the games in 6 h), everything else unchanged. Seed of the match: 8.
- G (capacity): the same network grown to a larger one without changing its outputs, then 6 h of the unchanged
  recipe. Job 117 (queued 2026-11-26 13:20 behind job 116): `scripts/grow_net.py` (new, helper-written, reviewed
  by the lead; tests/test_grow_net.py) grows B0 from 256x6 to 384x8 - about 3 times the weights; copies of units
  with randomly split outgoing weights, new blocks start as identity; outputs equal to ~4e-5 on the 360 checkpoint.
  Chosen size: on the helper's 2-core box self-play is 2.4x slower at 384x8 and 4.0x at 512x8 (Mac ratio unknown,
  read from the log). Differences from arms N and T: fresh optimizer and empty buffer (a grown net cannot resume
  the old optimizer state), and fewer games in the 6 h. Match seed 9. No existing code changed.
  Inputs (new features) are not tested here: there is no cheap, design-free test for them.
Job 116 = arms N and T (no code changed): train N, train T, match N, match T; about 26-28 h.
## Rule (fixed before the run), per arm
95% interval of the arm's win share against B0 (half-width about 1.55 points = about 11 Elo):
- lower bound above 50%: this factor is a limit of the plateau; it goes into the recipe (N: then separate learning
  rate from reuse).
- interval contains 50%: no effect above about 11 Elo from 6 h; this factor is not the main limit.
- upper bound below 50%: the change hurts (N: memorising; T: too few games) - recorded, not pursued.
Arms are compared with B0 only, not ranked against each other unless their intervals are disjoint.
Also logged, not part of the rule: policy/value loss curves of each arm.
## Result
Jobs 116 (75,753 s) and 117 (79,184 s). Each arm's last checkpoint vs B0 = C/1780, 4,000 games, same play search.
| arm | change | training in the 6 h | result vs B0 | Elo |
|---|---|---|---|---|
| N | lr 1e-4, 600 gradient steps (each position ~4 times) | 301 iterations (~4.3 h real: the Mac slept 16:50-18:28) | 1,871 = 46.8% [45.2, 48.3] | -22 [-33, -12] |
| T | self-play search 1,600 simulations / 4 deals | 233 iterations = 46,600 games | 2,000 = 50.0% [48.5, 51.5] | 0 [-11, +11] |
| G | network grown 256x6 -> 384x8, same outputs at the start | 152 iterations = 30,400 games (self-play 139 s per iteration, 3.0x); fresh optimizer and buffer | 1,945 = 48.6% [47.1, 50.2] | -10 [-20, +1] |
Buffer losses: N policy 0.51 / value 0.129 (B0's run 0.55 / 0.137); T policy 0.474 (sharper targets, not
comparable); G policy 0.559 flat, value 0.133 -> 0.130. Grown net vs original: 6.8e-05 (policy logits), 3.2e-06.
The G match took 16 h (15 s per game: the bigger net costs about 3x in the search too).

## Conclusion
By the rule, none of the three is the limit of the plateau, at the size these tests can see (about 11 Elo, 6 h):
- N hurts. Lower buffer loss with lower strength = the network fits its 100,000-position buffer too closely. Reuse
  above ~1.4 samples per position is harmful with this buffer (learning rate and reuse were changed together;
  reuse is the likely cause, not separated).
- T: no effect. Consistent with L-048/L-049 (search is nearly spent above 800 simulations; stronger targets gave
  nothing before, in smaller tests).
- G: no gain, possibly a small loss. This is the weakest test: a third of the games, a fresh optimizer, 6 h only.
  It excludes "more weights help quickly", not "a bigger network trained long enough is stronger". At 3x the cost
  per search it would also have to gain more than a 3x larger search budget does to be worth it.
What the three do NOT cover: the network's inputs (earlier small tests L-052, L-063 found nothing, at +-50 Elo), and
the search's handling of hidden cards - each deal is searched as if both players saw all cards; L-085 measured a
consistent value bias from this in the canvas step, and L-007/L-016 showed how much a search that sees the true
cards gains. With the cheap knobs excluded, that is where the remaining candidate lies. Whether there is much
headroom left at all is unmeasured. L-092.
