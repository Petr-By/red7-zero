# 045-belief-full-rules
Date: 2026-10-23   Code: 3c21db8

## Hypothesis
On the full rules with our network playing both sides, the public round history reveals more about the opponent's hand than the current position alone (exp 028 found ~0.3 points on the old rules)

## Setup
scripts/belief_full.py (full-rules port of exp 028's belief_test.py). 3,000 games, iteration 360 on both sides (most
likely move, 15% sampled), 538,292 decisions with more than one legal move. Target: the opponent's hand cards that are
not known (known hand cards excluded, exp 041); "unseen" excludes own hand, palettes, canvas, piles, known deck top.
Models (MLP 512x2): current = 458-number observation + unseen mask + hand size; history = + the round's last 12 moves.
Test = 20% of games held out; metric cross-entropy per unseen card vs the uniform guess k/|unseen| (what the honest
search samples), and top-k hit rate.

## Result
| model | CE bits/card (uniform 0.7346) | gain | top-k hit (uniform 22.7%) |
|---|---|---|---|
| current position | 0.7151 | 2.7% | 30.1% |
| + round history | 0.7138 | 2.8% | 30.2% |
Both overfit after the first epoch (games are long runs of correlated positions); more data or regularisation could
add a little. History adds ~0.2 points over the current position.

## Conclusion
Same picture as the old rules (L-042): play reveals little about the hand in bot-vs-bot play, and the round history
adds almost nothing beyond what the current position shows. The current position alone does improve the guess of
which cards the opponent holds (30% vs 23% top-k hit), which uniform deals in the search ignore: belief-weighted deals
(B-011/B-034) remain a possible but small lever. Human opponents are unmeasured (their hands are never seen). L-061.
