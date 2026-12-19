# 028-belief-test
Date: 2026-10-17   Code: 4dfb85b

## Hypothesis
If a network that sees the public history of the round predicts the opponent's hand clearly better than the uniform guess our search uses (cross-entropy per unseen card down by >= 10%, top-k hit rate well above uniform), hidden-card reasoning is a real source of strength and a belief network + search (B-034) is the main direction. If the history adds little over the current state, it is not.

## Setup
Code: scripts/belief_test.py (`gen` = self-play positions, `train` = predictor + metrics). Cloud container (2 cores).
Data: both seats played by the KL-limited PPO policy (exp 026, iteration 1300), moves sampled from it. Pass 1: 6,000
games / 355k positions; pass 2: 16,000 games / 941k positions. 20% of games held out for testing.
At each decision (forced moves skipped) the observer's target is the opponent's true hand. Cards the observer cannot
see ("unseen": not in own hand, either palette, the canvas played this round, or the score piles) are the candidates;
the search today samples the opponent's hand uniformly from them. Predictors (MLP 3 x 512, 49 sigmoid outputs, loss on
unseen cards only): `current` = the agents' normal 208-number input + unseen mask + hand size; `history` = the same
plus the last 12 moves of the round (who moved, move type, cards, rule before, mover's palette before).
Pass 2: AdamW lr 5e-4, weight decay 1e-4, dropout 0.2, best of 8 epochs.
Metrics on held-out positions: cross-entropy per unseen card (bits) vs the uniform guess; top-k hit rate = share of
the k cards ranked highest that the opponent really holds (uniform = random ranking).

## Result
| predictor (pass 2, 189k test positions) | cross-entropy reduction vs uniform | top-k hit rate (uniform 17.3%) |
|---|---|---|
| current position only | 1.6% | 23.3% |
| current position + round history | 1.9% | 23.9% |

By move number within the round (history model, pass 2): moves 0-1: 0.4% / 22.8% (uniform 20.7%); moves 2-5: 1.6% /
24.9% (19.0%); moves 6+: 3.3% / 23.5% (14.2%). Pass 1 (355k positions, no regularisation): history 0.4%, current
-0.5% (overfitting); top-k 22.6% / 22.1%. Raw: result_*.json, train_*.log.

In bits: the uncertainty about a 7-card hand among ~25 unseen cards is about log2(C(25,7)) = 18 bits; the history
model removes roughly 0.3 of them.

## Conclusion
Refuted at the 10% bar. The opponent's hand is almost as uncertain after watching the round as before: the best
predictor beats the uniform guess by 1.9% in cross-entropy, and the round's history adds only 0.3 points over the
current position. The top-k gain (17% -> 24%) comes mostly from the current position (which cards a policy tends
to keep), not from the history. Late in a round the history helps a little more (3.3%).
Caveats: (1) a learned predictor gives a lower bound on the information; a better model (or an exact Bayesian
posterior using the opponent's policy) could find more, but doubling the data moved the history-over-current gain
only from ~0 to 0.3 points. (2) Measured against one opponent policy (PPO); a different opponent reveals different
amounts. (3) It measures prediction, not playing strength.
What it changes: a belief network (B-034) cannot do much better than uniform worlds in Red7 at this level of play,
so belief-weighted world sampling is unlikely to be the big lever. See L-042.

## Follow-up: the "lowest drawing card" inference (user's hypothesis, 2026-10-17)
User: the colour of a canvas card sets the rule, so a careful player discards the LOWEST card of that colour that still
earns the draw; a drawing red 4 then says "no other red that would have drawn". Is this information real?
`canvas_discard_check.py` (1,500 games per agent, most likely move) and `exclusion_decay_check.py` (400 games, PPO):

1. Our agents follow the heuristic. On drawing canvas plays they held a lower same-colour card that would also have
   drawn in 4.9% (PPO) / 2.6% (AlphaZero raw) of plays (an other same-colour card was in hand in 42-44%). Non-drawing
   plays are looser (a same-colour card that would have drawn: 6.3% / 2.5%; a lower one: 9.4% / 7.7%).
2. The inference is correct at the moment of the play (an excluded card is in hand 3.7% of the time) but washes out:
   at the observer's next decisions an excluded card is in the opponent's hand 9.2% of the time vs 15.3% for an
   average unseen card. Reason: the draw bonus (advanced rule, always on in our engine) refreshes the opponent's hand
   with a random deck card on most turns, and an excluded card is in the deck, so it can come right back.
3. It covers few cards: on average 1.25 of ~28 unseen cards are excluded per position (the range between palette size
   and the played number is narrow).
4. A belief that down-weights excluded cards does not beat the uniform guess in cross-entropy when it trusts the
   exclusion too much (x0.15: -0.6%, x0.05: -1.5%); the right weight (~0.6) gives a gain of well under 1%.
Conclusion: the user's inference is real and our agents act on it, but in our rules (advanced draw always on) hand
churn and narrow exclusions keep its value small, consistent with the ~2% of the learned predictor. With the basic
rules (no draw bonus) hands are not refreshed and inferences should last longer: untested.
