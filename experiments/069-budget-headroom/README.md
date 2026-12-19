# Exp 069 - is there still better play? 4x search budget vs the normal budget (2026-11-28)
## Question
Question: have we mostly reached the best play that Red7's randomness allows? Unmeasured. Direct test: does the same
engine get stronger with 4 times the thinking time? (L-048, October, network 360, old search, 200 games: 3,200 vs 800
simulations 58% [51, 64].)
## Setup
Network C/400, play search (noise-aware Gumbel root, lambda 3). B = `azgz-search:<C400>:1600:4:3` (the play-time
budget). Two ways to spend 4x, 2,000 games each vs B:
- D8: `azgz-search:<C400>:6400:8:3` (twice the deals, twice the simulations per deal). Seed 13. Runs first.
- D4: `azgz-search:<C400>:6400:4:3` (same 4 deals, 4x per deal; the L-048 design). Seed 14.
About 6 h each (one side costs 4x). Job 119. No code changed. One match was planned; the second split was added
so that a null result cannot be blamed on the wrong split - he can cancel it.
## Rule (fixed before the run)
Per match, 95% interval of the 4x side's win share (half-width about 2.2 points = about 15 Elo):
- lower bound above 50%: better play exists and the engine with more time finds it; the Elo gain is the headroom
  that search alone still reaches. Then the question is how to get it at normal cost (the network failed to absorb
  a stronger teacher in 6 h, exp 067 arm T), and the single-tree search test becomes more interesting.
- both intervals contain 50%: 4x thinking buys less than about 15 Elo: first real evidence that this approach is
  near its ceiling; with exp 067 and L-042/L-061 this supports stopping strength work here. It does not prove that
  no other method could play better.
## Result
Job 119, 38,787 s. C/400, play search, 4x budget vs the normal 1,600 simulations over 4 deals, 2,000 games each:
| 4x side | simulations per deal | wins | share | Elo |
|---|---|---|---|---|
| D8: 6,400 over 8 deals | 800 | 1,212 | 60.6% [58.4, 62.7] | +75 [+59, +90] |
| D4: 6,400 over 4 deals | 1,600 | 1,057 | 52.9% [50.7, 55.0] | +20 [+5, +35] |
(normal: 400 simulations per deal.)

## Conclusion
- By the rule: better play exists and the engine finds it with more time. We are NOT at the best play Red7 allows:
  thinking time alone is worth +75 Elo, more than the week's other gains together (+48).
- The split decides: the two intervals do not overlap. Searching each deal 4x deeper gives +20 Elo; doubling the
  number of deals (and the depth) gives +75. The engine is limited by how few deals it averages over, far more
  than by how well it searches each one - in line with L-048 ("search nearly spent above 800") and with the
  noise-aware root's gains (exp 058). More deals may pay further (16, 32); untested.
- Use now: play with `6400:8`; at 0.20 s per decision for 1,600/4 that is about 0.8 s.
- For training: the gain comes from averaging over deals at decision time. A network would have to learn that
  average; a 2x stronger teacher gave nothing in 6 h (exp 067 arm T, 1,600/4 - which doubled deals AND depth), so
  cheap absorption is not shown. Open.
- Caveat: self-play of one network; both sides share its blind spots. L-094.
