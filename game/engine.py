"""Red7 game engine: step(), new_round(), new_game(), play_full_game()."""

from __future__ import annotations
import random
from typing import List, Optional, TYPE_CHECKING

from .cards import Card, Color, make_deck
from .rules import qualifying_cards, is_winning
from .state import GameState
from .actions import Action, legal_actions, FORFEIT

if TYPE_CHECKING:
    pass


class InsufficientCardsError(Exception):
    """Raised when there aren't enough cards to start a new round."""


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def new_game(action_rules: bool = False, seed: Optional[int] = None) -> GameState:
    """Create a new game (first round)."""
    return new_round(existing_state=None, action_rules=action_rules, seed=seed)


def new_round(
    existing_state: Optional[GameState] = None,
    action_rules: bool = False,
    seed: Optional[int] = None,
) -> GameState:
    """
    Start a new round.

    If existing_state is provided, carry over scores and score_piles and
    remove scored cards from the new deck.
    """
    rng = random.Random(seed)

    # Carry over scores
    if existing_state is not None:
        scores      = list(existing_state.scores)
        score_piles = [list(sp) for sp in existing_state.score_piles]
        a_rules     = existing_state.action_rules
    else:
        scores      = [0, 0]
        score_piles = [[], []]
        a_rules     = action_rules

    # Build and shuffle deck (exclude scored cards)
    scored_cards = score_piles[0] + score_piles[1]
    deck = [c for c in make_deck() if c not in scored_cards]

    if len(deck) < 16:
        raise InsufficientCardsError(
            f"Only {len(deck)} cards remain — cannot deal a new round."
        )

    rng.shuffle(deck)

    # Deal: 7 cards each, then 1 palette card each
    hands     = [deck[0:7], deck[7:14]]
    palettes  = [[deck[14]], [deck[15]]]
    draw_deck = deck[16:]

    # Starting canvas: the "You Are Playing Red" card — represented as Card(7, RED)
    canvas = [Card(7, Color.RED)]

    # First player: the one whose palette is NOT the highest under Red
    # (leader under Red goes second; opponent goes first)
    p0_leads = palettes[0][0] > palettes[1][0]  # Card comparison (number, then color)
    first_player = 1 if p0_leads else 0

    return GameState(
        palettes       = palettes,
        hands          = hands,
        canvas         = canvas,
        draw_deck      = draw_deck,
        active         = [True, True],
        current_player = first_player,
        scores         = scores,
        score_piles    = score_piles,
        action_rules   = a_rules,
        round_over     = False,
        round_winner   = None,
        game_over      = False,
        game_winner    = None,
    )


def step(state: GameState, action: Action) -> GameState:
    """
    Apply action to state and return new state.
    Input state is not mutated.
    Caller must only pass legal actions.
    """
    s  = state.copy()
    cp = s.current_player

    if action.action_type == 'forfeit' or not s.hands[cp]:
        s.active[cp] = False
        _check_round_over(s)
        return s

    if action.action_type in ('palette', 'palette_canvas'):
        # Play hand_card to palette
        s.hands[cp].remove(action.hand_card)
        s.palettes[cp].append(action.hand_card)
        if s.action_rules:
            _apply_action_rule(s, action.hand_card)

    if action.action_type in ('canvas', 'palette_canvas'):
        # Determine which card goes to canvas
        canvas_card = action.canvas_card if action.action_type == 'palette_canvas' else action.hand_card
        s.hands[cp].remove(canvas_card)
        s.canvas.append(canvas_card)
        _apply_advanced_draw(s, canvas_card)

    _check_round_over(s)

    # Advance to opponent if round not over
    if not s.round_over:
        s.current_player = s.opponent()

    return s


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #

def _apply_advanced_draw(state: GameState, discarded_card: Card) -> None:
    """Draw bonus: if discarded card's number > palette size → draw 1 card."""
    cp = state.current_player
    if discarded_card.number > len(state.palettes[cp]) and state.draw_deck:
        state.hands[cp].append(state.draw_deck.pop(0))


def _apply_action_rule(state: GameState, card: Card) -> None:
    """
    Apply odd-card action rule effects. Only called when action_rules=True.

    Greedy automatic resolution (no extra player choices):
      7: Discard best valid palette card to canvas (must keep player winning)
      5: Play best valid hand card to palette (must keep player winning)
      3: Draw one card from draw deck
      1: Take opponent's weakest palette card (cannot take their only card)
    """
    cp  = state.current_player
    opp = state.opponent()

    if not card.is_odd():
        return

    if card.number == 3:
        if state.draw_deck:
            state.hands[cp].append(state.draw_deck.pop(0))

    elif card.number == 7:
        # Discard own palette card to canvas; must still be winning under new rule
        best_card = None
        for c in state.palettes[cp]:
            remaining = [x for x in state.palettes[cp] if x != c]
            if is_winning(remaining, state.palettes[opp], c.color):
                if best_card is None or c > best_card:
                    best_card = c
        if best_card is not None:
            state.palettes[cp].remove(best_card)
            state.canvas.append(best_card)
            _apply_advanced_draw(state, best_card)

    elif card.number == 5:
        # Play best hand card to palette; must still be winning
        best_card = None
        rule = state.current_rule()
        for c in state.hands[cp]:
            new_pal = state.palettes[cp] + [c]
            if is_winning(new_pal, state.palettes[opp], rule):
                if best_card is None or c > best_card:
                    best_card = c
        if best_card is not None:
            state.hands[cp].remove(best_card)
            state.palettes[cp].append(best_card)

    elif card.number == 1:
        # Take opponent's weakest palette card (min card) if they have > 1
        if len(state.palettes[opp]) > 1:
            weakest = min(state.palettes[opp])
            state.palettes[opp].remove(weakest)
            state.draw_deck.insert(0, weakest)  # place on top


def _check_round_over(state: GameState) -> None:
    """Check if the round is over and end it if so."""
    still_active = [i for i in (0, 1) if state.active[i]]
    if len(still_active) == 1:
        _end_round(state, winner=still_active[0])
    elif len(still_active) == 0:
        _end_round(state, winner=state.current_player)


def _end_round(state: GameState, winner: int) -> None:
    """Score the winner's qualifying cards and check for game end."""
    rule = state.current_rule()
    scored = qualifying_cards(state.palettes[winner], rule)
    points = sum(c.number for c in scored)

    state.scores[winner] += points
    state.score_piles[winner].extend(scored)
    for c in scored:
        state.palettes[winner].remove(c)

    state.round_over  = True
    state.round_winner = winner

    if state.scores[winner] >= state.TARGET_SCORE:
        state.game_over  = True
        state.game_winner = winner


def play_full_game(
    bot0,
    bot1,
    action_rules: bool = False,
    seed: Optional[int] = None,
) -> dict:
    """
    Play a complete game between two bots.

    Returns dict with keys: winner, scores, rounds, history.
    """
    bots  = [bot0, bot1]
    state = new_game(action_rules=action_rules, seed=seed)
    history = []
    round_count = 0
    rng = random.Random(seed)

    while not state.game_over:
        round_count += 1
        while not state.round_over:
            cp      = state.current_player
            actions = legal_actions(state)
            action  = bots[cp].choose_action(state, actions)
            history.append((state.copy(), action))
            state = step(state, action)

        if not state.game_over:
            state = new_round(existing_state=state, seed=rng.randint(0, 2**32))

    return {
        'winner':  state.game_winner,
        'scores':  list(state.scores),
        'rounds':  round_count,
        'history': history,
    }
