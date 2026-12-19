# Red7: the methods, explained

> Written during the reduced-rules phase (experiments 000-028): input sizes, best settings and ratings below refer to that phase. The full-rules engine (458 inputs, Gumbel root with a noise-aware final choice, many-deal search) is summarised in [RESULTS.md](RESULTS.md).

This page explains every method we have actually used for Red7, with a picture for each, and what every knob (hyperparameter) does.
It is written to be read without remembering abbreviations: each one used in the code is spelled out where it first appears and again in the glossary at the end.
New methods get a section here when we try them.

Contents
1. [The network: what it sees and what it says](#1-the-network)
2. [Tree search: thinking ahead by simulation](#2-tree-search)
3. [Hidden cards: guessing worlds](#3-hidden-cards)
4. [The AlphaZero self-play loop](#4-the-alphazero-self-play-loop)
5. [Network-guided search](#5-network-guided-search)
6. [The value target](#6-the-value-target)
7. [How we measure strength](#7-how-we-measure-strength)
8. [What we have learned so far](#8-what-we-have-learned-so-far)
9. [Hyperparameter cheat sheet](#9-hyperparameter-cheat-sheet)
10. [Glossary](#10-glossary)

---

## 1. The network

![What the network sees and outputs](img/01_network.svg)

The network is a function from a position to two answers.

- **Input (208 numbers).** Everything the player to move can legally see: their own hand, both palettes, the top canvas card, the active rule, the scores, hand sizes and how many cards are left in the deck. Each group of 49 numbers is one slot per card (49 cards = 7 colours × 7 numbers), set to 1 if that card is there.
  The opponent's hand and the deck order are **not** in the input, because a real player cannot see them.
- **Policy ("which move?").** One score for each of 2,500 possible move slots. A move is one of: forfeit the round, play a card to your palette, play a card to the canvas (which changes the rule), or both. Slots for illegal moves are thrown away and the rest are turned into probabilities that add up to 1.
- **Value ("am I winning?").** One number between -1 (I will lose) and +1 (I will win). What exactly "winning" means is chosen by the value target (section 6).
- **Size.** An input layer and 6 residual blocks, each 256 numbers wide (`--hidden 256 --blocks 6`). A residual block is two layers whose output is added back onto its input, which makes deeper networks easier to train. We tried a bigger network (384 wide, 8 blocks): no gain, twice the cost.

## 2. Tree search

![One simulation of tree search](img/02_tree_search.svg)

Tree search ("Monte Carlo tree search") decides a move by imagining many short futures.
One **simulation** is the four steps in the picture; we repeat it `sims` times per move and then play the move that was visited most.

- **Select:** walk down the tree, at each position choosing the move with the best score = how good it looked so far + a bonus if it has been tried rarely. The bonus is what makes the search explore instead of only repeating its current favourite.
- **Expand:** add one new position to the tree.
- **Evaluate:** in *plain tree search*, play random moves until the round ends and use the score difference, squashed into -1..+1 with tanh(difference / 20). In *AlphaZero*, ask the network's value instead (section 5).
- **Back up:** add the result to every position on the path, flipping the sign at each level, because a good position for me is a bad one for my opponent.

Plain tree search needs no training at all. In the code its exploration rule is called UCT ("upper confidence bound applied to trees"), with bonus size √2.

Knobs:
- `sims`: simulations per move. More = stronger and slower. For plain tree search each 4× more simulations bought about +86 rating points (200 → 800).

## 3. Hidden cards

![Guessing K worlds](img/03_hidden_cards.svg)

The tree in section 2 needs to know every card to step forward. In Red7 you do not know the opponent's 7 cards or the deck order.
Our **honest search** handles this by guessing: shuffle all unseen cards, deal the opponent a random hand from them, and search in that imagined world. It does this for K different guesses, gives each guess its own tree with sims / K simulations, and adds up the results per move. (The literature calls this "determinization" or "perfect-information Monte Carlo".)

- The **oracle** is the same search on the true cards. It cheats, so it is only a reference for what the hidden information is worth (about +630 rating points), never a fair opponent to measure against. Our very first AlphaZero search accidentally searched the true cards; this "leak" was found and fixed.
- The bot names in the code: `fair:<sims>:<K>:value` = honest plain tree search, `oracle:<sims>` = cheating reference.

Knobs:
- `K` (number of guessed worlds): more guesses = less dependence on one lucky or unlucky guess, but the simulation budget is split, so each tree is shallower. Each tree needs more simulations than there are legal moves (about 28 at the start of a game), or its choice is close to random. Best found: K = 5 for plain tree search, K = 2 for the network-guided search.
- Aggregation (`visits` or `value`): add up visit counts, or the average value per move, across the K trees. Average value was better for plain tree search.

A known weakness of guessing worlds: the search assumes it could play a *different* move in each imagined world, as if it knew the cards. This is called "strategy fusion". More simulations do not remove it. It is a candidate explanation for the plateau in section 8 (not proven).

## 4. The AlphaZero self-play loop

![The self-play loop](img/04_selfplay_loop.svg)

AlphaZero learns only from games against itself. One **iteration** = one trip around the loop:

1. **Play** `--games-per-iter` games (we use 200). Every move is chosen by the network-guided search of section 5. For the first `--temp-moves` moves (30) of each game the move is drawn at random in proportion to the search's votes, so that games differ; after that the top move is played.
2. **Store** one training example per position (about 55 per game): what the player saw, the search's vote share per move (the **policy target**) and the outcome (the **value target**, section 6). A memory of the last `--buffer` positions (100,000) is kept, so the network also trains on recent older games.
3. **Train** with `--grad-steps` updates (200), each on `--batch` random examples (256), step size `--lr` (0.001). The policy is trained to copy the search's votes (cross-entropy loss), the value to predict the outcome (squared error).
4. The improved network guides the next games. The key idea: search + network plays better than the network alone, so the search's votes are always a target slightly above the network's own level, and the network climbs towards it.

The fast "Rust engine" (`--engine rust`) runs the game rules and the search in compiled Rust code; only the network runs in Python. It changes speed only, not results: 200 games at 800 simulations take about 12 s instead of 75 s.

## 5. Network-guided search

![How a move is picked inside the tree](img/05_guided_search.svg)

AlphaZero's search is the tree search of section 2 with two changes:
- the move score inside the tree uses the network's **policy** as a hint (the formula above, called PUCT in the code: "predictor + upper confidence bound applied to trees");
- a new position is not finished with random moves; the network's **value** is used as its result.

It runs inside the K guessed worlds of section 3, so it is honest. In the code: `az-honest:<checkpoint>:<sims>:<K>`.

Knobs:
- `--sims`: simulations per move during self-play. This turned out to be the strongest knob we have (section 8). Best so far: 3,200.
- `--K`: guessed worlds per move. Best so far: 2.
- `c_puct` (fixed at 1.0 in the code, never tuned): how much the network's hint counts against what the search has measured. High = explore what the network likes; low = stick with moves that have scored well.
- **Root noise** (training only; noise share 0.25 and "spikiness" 0.3, fixed in the code): random noise mixed into the network's hints at the top of the tree, so self-play sometimes tries moves the network dislikes and can discover it was wrong. The noise is drawn from a Dirichlet distribution (a random set of probabilities); a small spikiness value means the noise favours a few random moves strongly. Switched off when we measure strength.
- **Temperature**: how the final move is chosen from the votes. 1 = in proportion to votes (variety, used for the first 30 moves of training games); 0 = always the top move (rest of the game and all test games).

## 6. The value target

![Value target](img/06_value_target.svg)

The value number has to be trained against *something*. We have three choices (`--value-mode`):

- **round**: the score difference at the end of the current round, squashed to -1..+1. Close in time to the move, so it is a clean, easy signal, but it ignores how close the game is to 40 points.
- **game**: +1 if this player won the whole game, -1 if not. The real goal, but several rounds of card luck lie between a move and the game result, so the signal is very noisy. On its own it did not learn at all in 2,000 games.
- **mix** = (1 − λ) × round + λ × game, with λ ("lambda") set by `--value-lambda`. This is what made learning work. λ = 0.25 (mostly round, a little game) is best so far on two seeds; 0.5 is a bit worse, 0.75 clearly worse.

## 7. How we measure strength

- **Complete games**, to 40 points, never single rounds.
- **Seat balanced**: each pair of players plays the same number of games as first and second player.
- **Win rate with a 95% confidence interval**: the range where the true win rate lies with 95% probability (a Wilson interval). If two intervals overlap, we call the difference inconclusive.
- **Rating ladder**: every player plays every other player (Random, Greedy, honest tree search at 200 and 800 simulations, the oracle, and our networks). We then fit one number per player so that differences predict who wins (the Bradley-Terry model, on the familiar Elo scale). Random is fixed at 0. A gap of +100 means the stronger player wins about 64% of games, +200 about 76%, +400 about 91%.
  Ratings are only comparable *inside one ladder*: the same network has moved by up to ~35 points between ladders.
- **Opponents for reference**: Random (random legal moves), Greedy (simple one-move rule), honest tree search (`fair`), the cheating oracle.

## 8. What we have learned so far

![Search budget versus network strength](img/07_search_budget.png)

The main pattern: **the network ends up about as strong as the search that makes its training targets.** With 200 simulations per move it stopped at the level of 200-simulation tree search; with 800 at the 800 level; with 3,200 it went about 60 points above 800-simulation tree search. Going to 12,800 gave no detectable gain. Each 4× more search bought less: about +100, then +60, then about 0.

| What we changed | Effect on rating | Source |
|---|---|---|
| value target game → mix | from no learning to learning | experiment 005 |
| λ 0.5 → 0.25 | about +30 to +50 (2 seeds) | experiments 013, 018 |
| λ 0.5 → 0.75 | about −65 | experiment 013 |
| self-play search 200 → 800 simulations, K = 2 | about +100 | experiments 017-020 |
| 800 → 3,200 simulations | about +60 | experiments 022-024 |
| 3,200 → 12,800 simulations | no detectable gain | experiment 025 |
| 4× more training updates, learning-rate schedule, bigger network | no gain | experiment 013 |
| more search when *playing* (not training) | almost no gain | experiment 011, L-030 |
| more games past ~24,000 at fixed search | no gain | experiments 015, 020, 024 |

Best model today: about +565, trained with 3,200 simulations, K = 2, λ = 0.25, 24,000-40,000 games.
Full evidence for every line is in `docs/LEARNINGS.md` (L-numbers) and the experiment folders.

## 9. Hyperparameter cheat sheet

Flags of `scripts/train.py`. "Best" = the setting of the best model so far.

| Flag | What it controls | Best | What we learned |
|---|---|---|---|
| `--sims` | simulations per move in self-play | 3,200 | strongest knob; returns fade above 3,200 |
| `--K` | guessed worlds per move | 2 | 8 worlds was no better and slower |
| `--value-mode` | what the value is trained on | mix | game alone does not learn |
| `--value-lambda` | weight of the game result in mix | 0.25 | 0.75 clearly worse |
| `--games-per-iter` | self-play games per iteration | 200 | |
| `--grad-steps` | training updates per iteration | 200 | 800 was not better |
| `--batch` | examples per training update | 256 | |
| `--lr` | learning rate (size of each update) | 0.001 | cosine decay was not better |
| `--buffer` | positions kept in training memory | 100,000 | about 1,800 games |
| `--temp-moves` | moves per game chosen with variety | 30 | not tuned |
| `--hidden`, `--blocks` | network width and depth | 256, 6 | bigger: no gain |
| `--engine` | `rust` = compiled game + search | rust | speed only, same results |
| c_puct (in code) | trust in the network's hints | 1.0 | not tuned |
| root noise (in code) | exploration in self-play | 0.25 share, 0.3 | not tuned |

## 10. Glossary

- **AlphaZero**: self-play learning with a network that guides tree search (DeepMind, 2017).
- **MCTS**: Monte Carlo tree search (section 2).
- **UCT**: "upper confidence bound applied to trees", the exploration rule of plain tree search.
- **PUCT**: the same with the network's policy as a hint (section 5).
- **Determinization / PIMC**: "perfect-information Monte Carlo", searching guessed worlds (section 3).
- **Strategy fusion**: the flaw of guessed worlds, acting as if the hidden cards were known.
- **K**: number of guessed worlds per move.
- **λ (lambda)**: weight of the game result in the mixed value target.
- **Dirichlet noise**: random probabilities mixed into the root hints for exploration.
- **Temperature**: how random the final move choice is (1 = proportional to votes, 0 = best move).
- **Policy / value**: the network's two outputs ("which move", "who wins").
- **Iteration**: one round of play → store → train.
- **CI**: confidence interval (section 7).
- **Elo / Bradley-Terry**: the rating model of section 7.
- **Oracle**: the cheating reference bot that sees hidden cards.
- **Residual block**: two network layers whose output is added back to their input.
