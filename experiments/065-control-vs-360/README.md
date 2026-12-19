# Exp 065 - does more self-play still give strength? control C/400 vs 360 (2026-11-25)
## Question
Since 360 only the search has shown a gain (+22 Elo). C/400 (exp 051 control: 360 + 400 iterations = ~80,000 more
self-play games, current search as teacher; value explains 90.7% of the predictable variance vs 86.8%) has never
been matched against 360 with the play search. Does ordinary further training give strength, and which network
should the engine use?
## Setup
A = `azgz-search:experiments/051-score-head/C/ckpt_iter400.pt:1600:4:3`,
B = `azgz-search:experiments/029-full-rules-first-agents/az/ckpt_iter360.pt:1600:4:3`. 4,000 games, seed 5,
`scripts/h2h.py`. About 4.6 h. Job 114. No code changed.
## Rule (fixed before the run)
95% interval of A's win share (half-width about 1.55 points = about 11 Elo):
- lower bound above 50%: further self-play still gives strength; C/400 becomes the engine's network and
  longer training (with the new search as teacher only if it costs nothing) becomes the main route.
- interval contains 50%: no gain larger than about 11 Elo from 80,000 games: the loop has plateaued at this network
  and these inputs; next levers are inputs/capacity or the search over hidden cards, not more of the same training.
- upper bound below 50%: further training made it worse; then the training loop itself is examined (what drifted)
  before anything else.
## Result
Job 114, 29,947 s (8.3 h; 7.5 s per game against 4.1 in job 112 - the Mac was slower overnight, cause not checked;
the result is not affected). A (C/400) won 2,151 of 4,000 = 53.8% [52.2, 55.3], i.e. +26 Elo [+15, +37] against 360
with the same play search. First half 1,071/2,000, second half 1,080/2,000.

## Conclusion
By the rule: further self-play still gives strength. Six hours (80,000 games) of the unchanged recipe are worth
about +26 Elo on top of the +22 Elo of the new search (the two were measured separately; their sum, about +48 Elo
over 360 with the old search, assumes they add). The loop has not plateaued; plain longer training is the main
route. C/400 is the strongest measured network and becomes the engine's network
(`--ckpt experiments/051-score-head/C/ckpt_iter400.pt`; needs his approval). T/400 (exp 060) is equal to C/400
within +-15 Elo, so the teacher search made no detectable difference. L-090.
