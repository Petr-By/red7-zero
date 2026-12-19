# Exp 068 - what is hidden information worth to the current engine? (2026-11-28)
## Question
Exp 067 left the search's handling of hidden cards as the main remaining candidate. Before building a new search:
how much could knowledge of the opponent's hand give at most, and how much does PARTIAL knowledge give (the only
kind inference from the opponent's play could ever supply)? The expectation was that the full hand to be worth a lot
(L-007/L-016 showed that for weak engines); the new parts are the size at today's strength, the split hand vs deck,
and the partial arm.
## Setup
Network C/400, play search 1,600 simulations / 4 deals / lambda 3. Cheating variants, for measurement only
(new bot specs, helper-written; Params.peek in r7core):
- X `azgzx-search`: sees everything (every world is the true state).
- H `azgzp-search ... :1`: every world gives the opponent its true hand; the deck is still re-dealt.
- P `azgzp-search ... :0.3`: knows the opponent's cards from a random 30% of the card identities, fixed within a
  game (about 2 of 7 cards); everything else re-dealt.
The network's inputs stay honest in all variants (the peeked cards are dealt, not shown as public).
Each variant vs the honest `azgz-search`, 2,000 games (half-width about 2.2 points = about 15 Elo). The P arm was
added after review; about 3-4 h more.
## Rule (fixed before the run)
- H vs honest gives the ceiling for anything that models the opponent's hand; X minus H is the part that is pure
  luck of the deck and can never be earned.
- P is the decision arm: if P's lower bound is above 50% and P earns at least a quarter of H's Elo gain, partial
  knowledge pays roughly in proportion -> inferring the opponent's hand from their play (belief model feeding the
  deals) is worth building, next step = measure how much of the hand is actually inferable from logged games.
  If P's interval contains 50% while H is large: only near-complete knowledge helps -> belief modelling is unlikely
  to pay; the remaining candidate is how the search uses the deals (single tree over information sets), judged
  first on the decision benchmark.
- If even H is below about +30 Elo: hidden-card handling has little headroom; strength work at this level is
  close to done.
## Result
Job 118, 21,462 s (build 5 s, 194 tests pass, smokes, three matches of 2,000 games). C/400, play search, each
variant vs the honest engine:
| variant | knows | wins | share | Elo |
|---|---|---|---|---|
| P | opponent cards from a random 30% of card ids (about 2 of 7) | 1,149 | 57.5% [55.3, 59.6] | +52 [+37, +68] |
| H | the opponent's whole hand; deck re-dealt | 1,778 | 88.9% [87.4, 90.2] | +361 [+337, +386] |
| X | everything | 1,972 | 98.6% [98.0, 99.0] | about +740 (not meaningful as Elo this close to 100%) |

## Conclusion
- The opponent's hand is worth a great deal even at today's strength (+361 Elo); the deck order adds about as much
  again, and that part can never be earned.
- Partial knowledge pays less than proportionally: 30% of the hand gives 14% of H's Elo. The rule's bar for "worth
  building" (a quarter of H) is not met, but P is clearly above 50% - a middle case the rule did not define
  beforehand, reported as such.
- Scale: +52 Elo from two CERTAIN cards equals the whole gain since 360 (+48). A belief model supplies
  probabilities, not certain cards, so its attainable gain is a fraction of +52 - how large depends on how much of
  the hand can be inferred from the opponent's play, which is not known.
- Caveats: one network, one budget; P's known cards are random ones, while inference would tend to reveal specific
  kinds of cards (those the opponent's moves depend on), which could be worth more or less than random ones; X's
  root rule sees no spread between deals.
Next: measure inferability offline before building anything. L-093.

## Addendum (2026-11-28 19:55): the inferability measurement already exists - not rerun
This had been measured before. It was: L-042 (exp 028, 941k positions) and L-061 (exp 045, full
rules, 538k positions): the best learned predictor of the opponent's hand beats the uniform guess over unseen cards
by 2.7% in cross-entropy per card (top-k hit 30.1% vs 22.7%), and the move history adds almost nothing over the
current position (2.8% vs 2.7%); L-044 explains why (the draw bonus refreshes the hand with a random card on most
turns). That is roughly half a card's worth of soft information against the two CERTAIN cards that earn +52 Elo
here, so a belief model's attainable gain is a few Elo at most - below what a 4,000-game match can see. Belief
modelling is closed for Red7 by measurement on both sides: what the knowledge is worth (this experiment) and how
little of it can be had (L-042, L-061). The lead's proposal to measure it again was an error of not checking the
project's own notes first.
