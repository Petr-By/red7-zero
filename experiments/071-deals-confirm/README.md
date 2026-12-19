# Exp 071 - confirming match: 12,800 simulations over 32 deals vs 6,400 over 8 (2026-11-30)
## Question
A decision benchmark (exp 070, not in this repo) picks 12,800 over 32 deals (400 per deal) as the cheapest of the best settings; the
match-confirmed setting is 6,400 over 8 deals (exp 069). Is 12,800/32 really stronger in play? Last experiment
planned for Red7.
## Setup
C/400, play search. A = `azgz-search:<C400>:12800:32:3`, B = `azgz-search:<C400>:6400:8:3`. 1,000 games, seed 15,
`scripts/h2h.py`. About 7 h (6 times the normal cost per game). Job 121. No code changed.
## Rule (fixed before the run)
95% interval of A's win share over 1,000 games (half-width about 3.1 points = about 22 Elo):
- lower bound above 50%: 12,800/32 is confirmed and becomes the play setting (about 1.6 s per decision).
- interval contains 50%: no gain above about 22 Elo over 6,400/8; play stays on 6,400/8 (cheaper), and the
  benchmark's ranking of the large settings is not trusted beyond what matches confirmed.
- upper bound below 50%: the benchmark misranked; recorded as such; play stays on 6,400/8.
## Result
Job 121, 36,432 s (10.1 h; 36 s per game, about 8.5 times a normal game and more than the 6 times estimated; the
Mac ran at full load throughout). A (12,800 over 32 deals) won 558 of 1,000 = 55.8% [52.7, 58.9], i.e. +40 Elo
[+19, +62] against B (6,400 over 8 deals).

## Conclusion
By the rule: confirmed. 12,800 simulations over 32 deals is stronger than 6,400 over 8 and is the recommended
play setting (about 1.6 s per decision): `--sims 12800 --k 32`. Chained with exp 069 (+75 Elo for 6,400/8 over
1,600/4) that is roughly +115 Elo over the 1,600/4 setting, if the two gains add (measured in separate matches).
The decision benchmark ranked these settings correctly, so its further ranking - still rising at 64
deals - is credible but unconfirmed. L-096.
