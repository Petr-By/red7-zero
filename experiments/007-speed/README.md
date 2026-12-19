# 007-speed
Date: 2026-10-14   Code: working tree after 3149e8d (not yet committed when this was written)

## Hypothesis
The game is tiny, so self-play should be much faster than 111 s per 200-game iteration. Profiling the honest search at 200 sims, K=4 (cProfile, one cloud core) should show Python overhead, not arithmetic, dominating.

## Profile (before)
Per position (57 positions, 4,853 network evaluations): `legal_actions` 39% (called twice per tree node: once for the mask, once to build children), `network.eval()` called on every evaluation 19% (module tree walk), torch forward at batch size 1 ~35% (0.54 ms per call, of which the 2500-wide last policy layer and per-call dispatch dominate; real arithmetic ~0.03 ms), everything else (state copy, encoding, selection) <10%.

## Changes (all behind tests that compare with the original code)
1. game/rules.py: `is_winning` on integer card keys + cached (count, best card) per palette and rule; the original is kept as `is_winning_reference` (oracle in tests/test_fast_rules.py: 60,000 random palettes identical).
2. game/actions.py: `legal_actions` hoists the opponent summary per rule, inlines checks, and `legal_moves(state)` returns (actions, indices) from a cache keyed by (own hand, both palettes, rule); original kept as `legal_actions_reference` (identical lists, same order, along random games).
3. game/state.py: `GameState.copy` without dataclass __init__ (neural/encoder.py `card_index` without the enum `.value` descriptor).
4. neural/fast_net.py: `FastNet` = numpy eval-mode copy of Red7Net (BatchNorm folded into Linear, last policy layer only for legal actions, batch API). Matches torch to 1e-5 (tests/test_fast_net.py).
5. mcts/honest_search.py: the search is a generator (`search_iter`) that yields evaluation requests; `search()` drives it one position at a time (old API unchanged); `run_lockstep` advances several searches/games at once and evaluates all pending positions in one batch. training/self_play.py `generate_games(seeds, batch)`.
6. scripts/train.py: `--engine fast|torch` (default fast), `--sp-batch` (default 8), one BLAS thread per worker; HonestAZBot uses FastNet by default (evaluate.py/gauntlet benefit too).

## Result (Mac M5, 10 cores, machine otherwise idle; jobs 013/014)
Single process, 4 games, 200 sims, K=4 (same seeds): torch evaluator 27.0 ms/position; fast engine 8.5 (batch 1), 7.3 (2), 5.7 (4), 6.1 (8), 12.8 (16) ms/position.
Cloud core (2 cores): original code 172 ms/position -> 31-36 ms/position (5x).
8 processes, 1 iteration, 200 games, 200 sims, K=4: self-play 19.7 s (sp-batch 8), 22.9 s (batch 4); vs 111 s median in exp 006 (old code). Procs: 6 -> 26.4 s, 8 -> 22.9 s, 10 -> 22.3 s (sp-batch 4): scaling stops at ~8 processes.
48 games, torch vs fast engine with the new rules code in both: self-play 19.3 s vs 7.3 s, evaluation (40 games x 2 opponents) 13.6 s vs 5.3 s; identical positions (2,588), identical forfeit mass.
All 77 tests pass on the Mac (7 s).
Iteration estimate: ~20 s self-play + ~4 s training + ~15 s / 2 evaluation = ~32 s versus ~175 s: 5.5x. 60 iterations ~30 min instead of ~3.5 h.

## Conclusion
Supported: the game was never the bottleneck, Python overhead was. Remaining cost (cloud profile after the changes): numpy forward ~19%, legal-move generation for new nodes ~30%, tree bookkeeping the rest. Next levers, not done: compile the rules + search core (numba/C++/Rust; B-017), cheaper search schedules (playout-cap randomisation, B-018), lockstep batching for evaluation games. Caveats: the 16-game batch being slower than 4-8 is unexplained (cache pressure is a guess); the 8-process scaling limit is probably the P/E-core split (guess, not measured); the exp 006 comparison baseline comes from a different run than the exp 007 timing.
