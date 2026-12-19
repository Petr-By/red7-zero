# 004-honest-search
Date: 2026-10-13   Code: 00b0622

## Hypothesis
A determinized (PIMC) PUCT search that only uses information visible to the mover is exactly invariant to hidden cards, matches the old search on a fixed world, and the old network search measurably beats it at equal budget (the leak exists for the network search too).

## Setup
Code (new files only, no existing code edited): `mcts/honest_search.py` (HonestMCTSSearch, determinized PUCT, K sampled worlds, one honest root net call), `evaluation/az_bots.py` (HonestAZBot), `tests/test_honest_search.py` (6 tests: invariance to hidden cards, K=1 equals old search on a fixed world, budget, seed determinism).
Runner: `python experiments/004-honest-search/run_compare.py az-leaky:50 az-honest:50:4 --games 200` (az-leaky = old leaky network search, az-honest = honest; both use the same UNTRAINED Red7Net, torch seed 0).

## Result
- 6 unit tests pass (64 total on cloud and Mac). Honest search is exactly invariant to hidden cards; K=1 on a fixed world reproduces the old search's visit counts.
- FIRST run (az-leaky:50 vs az-honest:50:4, 200 games): leaky 27% / 25% (Mac). This contradicted the hypothesis and was a RED FLAG: diagnostics showed every net bot lost 0/300 to Random and Greedy. Cause: sign bug in mcts/search.py `_terminal_value` (L-015), the AZ search picks forfeit in 39/39 positions. Runs 002/003 (diag/, diag_patched/) are VOID: they used a stale copy of run_compare.py (L-017).
- Valid runs (job 004, PATCH_TERMINAL=1 = sign fixed at runtime, 300 games each, files in diag_patched_v2/):
  | matchup (A vs B) | A win rate [95% CI] |
  |---|---|
  | az-leaky:50 vs az-honest:50:4, net seed 0 | 72% [67,77] |
  | az-leaky:50 vs az-honest:50:4, net seed 1 | 72% [67,77] |
  | az-leaky:50 vs az-honest:50:4, net seed 2 | 67% [62,72] |
  | az-leaky:50 vs az-honest:50:1 | 58% [52,63] |
  | az-leaky:50 vs az-honest:50:2 | 66% [60,71] |
  | az-leaky:50 vs az-honest:50:10 | 77% [72,81] |
  | az-leaky:50 vs random | 59% [53,64] |
  | az-honest:50:4 vs random | 40% [34,45] |
  | az-leaky:50 vs greedy | 58% [52,63] |
  | az-honest:50:4 vs greedy | 34% [29,40] |
  Re-run job 006 on the Mac with the fix IN THE CODE (no runtime patch, 66 tests pass first) reproduced all 10 rows exactly (identical to diag_patched_v2/; raw files stay on the Mac in diag_fixed/, log in tools/queue/done/), so the table above stands for the repo as of commit 326ecff.
  (labels renamed 2026-10-13 from laz/haz; raw file names in diag_patched_v2/ keep the old names. az-leaky = existing search, sees hidden cards; az-honest = new honest search; untrained nets, same weights for both.)

## Conclusion
Partly supported. (1) The honest search is correct by construction and tests. (2) With the sign bug patched, the hidden-information leak is also present for the network search: 67-72% for the leaky search at equal budget over 3 net seeds; K=1 (information only) 58%, so part of the gap at K>1 is the smaller per-world budget (L-009), not only information. (3) The untrained honest bot at 12 sims/world is below Random, so absolute strength says nothing yet. Next: B-014 (fix the sign in the repo with approval), then rerun this table without the runtime patch, then B-015 (more sims per world).
