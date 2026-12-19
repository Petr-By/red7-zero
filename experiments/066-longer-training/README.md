# Exp 066 - does the gain from plain self-play continue? (2026-11-25)
## Question
Exp 065: C/400 (360 + 80,000 games, 6 h, unchanged recipe) is +26 Elo [+15, +37] over 360. Does 18 more hours of
the same recipe keep giving strength, and at what rate?
## Setup
The exp 051 control run C (stands at iteration 450) is copied here (state.pt, buffer.pkl, config, logs) and resumed
with the identical command, `--max-seconds 64800` (18 h, about 1,350 more iterations = 270,000 games; teacher =
current search, 800 simulations, 2 deals). Exp 051's folder is not touched. Then the last checkpoint L vs C/400,
both `azgz-search:<ckpt>:1600:4:3`, 4,000 games, seed 6.
 Job 115: 18 h + 5-8 h. No code changed.
Stop training early: `touch experiments/066-longer-training/C/STOP`.
## Rule (fixed before the run)
95% interval of L's win share against C/400 (half-width about 1.55 points = about 11 Elo):
- lower bound above 50%: the gain continues. Rate = Elo per 18 h, compared with 26 Elo per 6 h: at least half that
  rate per hour -> keep training as it is (and L becomes the new best network); clearly lower -> diminishing,
  look for what limits it (inputs/capacity, hidden-card search) while training continues in the background.
- interval contains 50%: the loop plateaued shortly after C/400; next lever is not more of the same.
- upper bound below 50%: training drifted; examine before anything else.
Also recorded: held-out value error (exp 062 data) and exact-suite misses of L are NOT part of the rule.
## Result
Job 115, 92,051 s. Training 18 h: iterations 451-1784 (266,800 more games; 356,800 in total since 360). Match
27,206 s (7 s per game): L = C/ckpt_iter1780.pt won 2,008 of 4,000 = 50.2% [48.7, 51.7], i.e. +1 Elo [-9, +12]
against C/400. First half 984/2,000, second half 1,024/2,000.
Training log, means per 150 iterations: policy loss 0.570 (1-150), 0.554 (151-300), then flat at 0.549-0.554 to
the end; value loss 0.141 -> 0.137 by iteration 750, then flat.

## Conclusion
By the rule: the loop plateaued shortly after C/400. 276,000 further games bought nothing measurable (at most
+12 Elo). The +26 Elo of C/400 over 360 was earned in the first ~300 iterations (that is where the policy loss
fell); since then both losses are flat. So "just train longer" is refuted for this recipe. What limits it is open:
(a) the training itself - constant learning rate 3e-4, each position sampled only ~1.4 times, buffer of 2.7
iterations: the weights may only jitter around a noise floor; (b) network inputs/capacity; (c) the teacher (search
at 800 simulations, 2 deals) no longer improving on the network enough. L-091.
