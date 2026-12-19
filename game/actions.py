"""Action dataclass and legal move generator for Red7."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from typing import List, Optional, TYPE_CHECKING

from .cards import Card
from .rules import is_winning, is_winning_reference, qualifying_cards, _summary, card_keys

if TYPE_CHECKING:
    from .state import GameState


@dataclass(frozen=True)
class Action:
    """
    One complete turn action.

    action_type: 'palette' | 'canvas' | 'palette_canvas' | 'forfeit'
    hand_card:   card played from hand to palette (for 'palette' and 'palette_canvas')
    canvas_card: card played to canvas (for 'canvas' and 'palette_canvas')

    Notes:
    - 'palette':        hand_card → palette
    - 'canvas':         hand_card → canvas  (hand_card used as canvas_card here)
    - 'palette_canvas': hand_card → palette, canvas_card → canvas
    - 'forfeit':        voluntary elimination
    """
    action_type:  str
    hand_card:    Optional[Card] = None
    canvas_card:  Optional[Card] = None

    def __repr__(self) -> str:
        if self.action_type == 'forfeit':
            return 'Action(forfeit)'
        if self.action_type == 'palette':
            return f'Action(palette, {self.hand_card})'
        if self.action_type == 'canvas':
            return f'Action(canvas, {self.hand_card})'
        if self.action_type == 'palette_canvas':
            return f'Action(palette+canvas, palette={self.hand_card}, canvas={self.canvas_card})'
        return f'Action({self.action_type})'


FORFEIT = Action('forfeit')


def _wins(my_keys: tuple, opp_sum, rule: int) -> bool:
    n1, m1 = _summary(my_keys, rule)
    if n1 == 0:
        return False
    n2, m2 = opp_sum
    return n1 > n2 or (n1 == n2 and m1 > m2)


def _legal_actions_uncached(state: 'GameState') -> List[Action]:
    """
    Return all legal actions for state.current_player.

    For each non-forfeit action, the player must be winning after the action.
    Forfeit is always legal (voluntary elimination).
    If hand is empty, only forfeit is legal.

    Same actions in the same order as legal_actions_reference(); the speed-up comes from working on integer card
    keys, caching the (count, best card) summary of a palette under a rule, and summarising the opponent's palette
    once per rule instead of once per candidate action.
    """
    cp  = state.current_player
    hand = state.hands[cp]
    if not hand:
        return [FORFEIT]

    opp = 1 - cp
    my_keys = card_keys(state.palettes[cp])
    opp_keys = card_keys(state.palettes[opp])
    cur = int(state.canvas[-1].color)
    hkeys = [c.number * 8 + c.color for c in hand]
    summ = _summary
    osum = [None] * 7                                # opponent (count, best card) per rule, filled on demand
    def opp_s(r: int):
        v = osum[r]
        if v is None:
            v = osum[r] = summ(opp_keys, r)
        return v

    actions: List[Action] = []

    # --- Option 1: play one card to the palette; rule unchanged ---
    n2, m2 = opp_s(cur)
    for card, k in zip(hand, hkeys):
        n1, m1 = summ(my_keys + (k,), cur)
        if n1 and (n1 > n2 or (n1 == n2 and m1 > m2)):
            actions.append(Action('palette', hand_card=card))

    # --- Option 2: play one card to the canvas only; palette unchanged, rule = card's color ---
    colors = [int(c.color) for c in hand]
    for card, r in zip(hand, colors):
        n1, m1 = summ(my_keys, r)
        if n1:
            n2, m2 = opp_s(r)
            if n1 > n2 or (n1 == n2 and m1 > m2):
                actions.append(Action('canvas', hand_card=card))

    # --- Option 3: one card to the palette, then another to the canvas ---
    for i, p_card in enumerate(hand):
        new_keys = my_keys + (hkeys[i],)
        won = {}                                     # rule -> does new_keys win under it (several cards share a color)
        for j, c_card in enumerate(hand):
            if j == i:
                continue
            r = colors[j]
            w = won.get(r)
            if w is None:
                n1, m1 = summ(new_keys, r)
                if n1:
                    n2, m2 = opp_s(r)
                    w = n1 > n2 or (n1 == n2 and m1 > m2)
                else:
                    w = False
                won[r] = w
            if w:
                actions.append(Action('palette_canvas', hand_card=p_card, canvas_card=c_card))

    actions.append(FORFEIT)
    return actions


_MOVES_CACHE: dict = {}
_MOVES_CACHE_MAX = 1 << 18


def legal_moves(state: 'GameState'):
    """(actions tuple, int64 array of their action indices) for state.current_player.

    The legal moves depend only on the mover's hand, both palettes and the current rule, never on the opponent's
    hand or the deck, so the K sampled worlds of one decision (and repeated positions in general) share one entry.
    """
    cp = state.current_player
    hand = state.hands[cp]
    cur = state.canvas[-1].color
    key = (tuple([c.number * 8 + c.color for c in hand]), card_keys(state.palettes[cp]),
           card_keys(state.palettes[1 - cp]), cur)
    hit = _MOVES_CACHE.get(key)
    if hit is None:
        from neural.encoder import action_to_index
        acts = tuple(_legal_actions_uncached(state))
        hit = (acts, np.array([action_to_index(a) for a in acts], dtype=np.int64))
        if len(_MOVES_CACHE) >= _MOVES_CACHE_MAX:
            _MOVES_CACHE.clear()
        _MOVES_CACHE[key] = hit
    return hit


def legal_actions(state: 'GameState') -> List[Action]:
    """All legal actions for state.current_player (a fresh list; see legal_moves for the cached form)."""
    return list(legal_moves(state)[0])


def legal_actions_reference(state: 'GameState') -> List[Action]:
    """
    Original implementation, kept as the oracle for tests. Return all legal actions for state.current_player.

    For each non-forfeit action, the player must be winning after the action.
    Forfeit is always legal (voluntary elimination).
    If hand is empty, only forfeit is legal.
    """
    cp  = state.current_player
    opp = state.opponent()

    actions: List[Action] = []

    if not state.hands[cp]:
        return [FORFEIT]

    hand    = state.hands[cp]
    my_pal  = state.palettes[cp]
    opp_pal = state.palettes[opp]

    # --- Option 1: Play one card to palette ---
    for card in hand:
        # Simulate: add card to palette, check winning under current rule
        new_pal = my_pal + [card]
        if is_winning_reference(new_pal, opp_pal, state.current_rule()):
            actions.append(Action('palette', hand_card=card))

    # --- Option 2: Play one card to canvas only ---
    for card in hand:
        new_rule = card.color
        # Must be winning under new rule (palette unchanged)
        if is_winning_reference(my_pal, opp_pal, new_rule):
            actions.append(Action('canvas', hand_card=card))

    # --- Option 3: Play one card to palette, then one to canvas ---
    for p_card in hand:
        new_pal = my_pal + [p_card]
        # Remaining hand cards after removing p_card
        remaining = [c for c in hand if c != p_card]
        # If there are duplicates and we picked one, we must handle properly
        # Use index-based removal for safety with duplicate cards
        remaining = list(hand)
        try:
            remaining.remove(p_card)
        except ValueError:
            continue

        for c_card in remaining:
            new_rule = c_card.color
            if is_winning_reference(new_pal, opp_pal, new_rule):
                actions.append(Action('palette_canvas', hand_card=p_card, canvas_card=c_card))

    # Forfeit always legal
    actions.append(FORFEIT)

    return actions
