# 049-gumbel-from-scratch
Date: 2026-11-16   Code: b2d7917

## Hypothesis
A network trained from scratch with the Gumbel AlphaZero root (Gumbel-Top-k + sequential halving, completed-q policy targets) and played with the Gumbel search beats iteration 360 with the current search over 1,000 games at the play settings (1600 sims, K=4)

## Why
A recorded position (tests/data_gumbel.json): the opponent had no cards, so the turn was exactly computable: violet 5 -> (5)
violet 2 -> discard yellow 2 = +14; the engine advised +10/+12 lines. Iteration 360's prior put 96% on green 4 at the
5's extra card; PUCT visits followed the prior even where values were exact (finish +10 got 60% of the visits vs +12
for a discard). Policy targets = visit counts, so the network never learns such gaps (the value head estimated the
position at +0.72 = the +14 line; the policy pointed elsewhere). Decision: train a new network, judge it by >= 1,000 games.

## Setup
- search.rs Params.gumbel (Danihelka et al. 2022, "Policy improvement by planning with Gumbel"): root candidates =
  top-16 by g + log prior (g ~ Gumbel(0,1) in self-play, 0 in play/analysis); each deal's budget split by sequential
  halving over them (halving on g + logit + sigma(q); sigma(q) = (50 + K * max deal visits) * (q + 1) / 2); move = best
  g + logit + sigma(deal-averaged q) among the last candidates; policy target = softmax(logit + sigma(completed q)),
  unvisited moves get v_mix. PUCT below the root unchanged (incl. exact own-turn handling, neutral give-up prior).
  No Dirichlet noise and no temperature with Gumbel (the Gumbel draw explores). FSearcher(gumbel=), chosen(),
  FSelfPlay(gumbel=), train.py --gumbel (R7_GUMBEL=1 in every worker), bots azg-search.
- Check on the recorded +14 position with 360's net: at 1600 sims K=4 and 800 sims K=2 the Gumbel search picks
  violet 5, then violet 2, then discard yellow 2 (+14); PUCT does not (tests/test_gumbel.py with a 97% prior on green 4).
  At 200 sims K=4 it still misses (too few visits per deal for 3 decisions).
- Job 091: rebuild + tests; sanity 108 games 360+Gumbel vs 360 at 800 sims K=2 (stop if < 30%); train FROM SCRATCH
  with --gumbel 12 h, 9 processes, 800 sims K=2, lambda 0.25, current rules (458 inputs); pick the best of the last three
  checkpoints by 150 games each vs 360 (800 sims K=4); FINAL: 1,000 games at the play settings (1600 sims K=4),
  new net + Gumbel search vs 360 + current search; then 1,000 games 360 + Gumbel search vs 360 (search alone).

## Result
Training: 838 iterations, 167,600 games in 12 h (~48 s per iteration); policy loss 1.11 -> 0.99, value loss 0.147 -> 0.125.
Sanity (360 + Gumbel search vs 360 + PUCT, 800 sims K=2, 108 games): 38.9% [30.2, 48.3] (gate 30% passed).
Checkpoint pick (vs 360, 800 sims K=4, 150 games each): iter 750 40.7% [33.1, 48.7], 790 37.3%, 830 37.3% -> 750.
**Final (1,000 games, 1600 sims K=4): new net 750 + Gumbel vs 360 + PUCT: 36.1% [33.2, 39.1].** Clearly weaker.
**Search only (1,000 games, 1600 sims K=4): 360 + Gumbel vs 360 + PUCT: 52.7% [49.6, 55.8].** No significant difference
(at 800 sims K=2 the same pairing was 38.9%: the Gumbel root needs the bigger budget).

Job notes: job 091 stopped after training (exit 8): the pick script was named select.py, which shadowed the stdlib
`select` module that subprocess imports (the traceback looked like a parsing bug). Renamed pick_ckpt.py, fixed the
3-digit iteration parsing, and sent the inner h2h output to stderr (BEST=$(...) captured it in job 092b). Jobs 092b/093
ran the pick and the matches.

## Conclusion
Not supported. Gumbel training from scratch with 800 sims K=2 reaches only ~36% vs 360 after 167k games (360 had ~72k
games of PUCT training), and the last ~16k games show no progress. Likely cause (not measured): the Gumbel policy target
is built from per-move values, which with K=2 deals are noisy; PUCT's visit-count targets are more robust to that.
At play time the Gumbel root with 360's network is on par with PUCT at the play budget. Follow-up: exp 050
(continue from iteration 830 with 3,200 sims over K=8). L-069.
