"""
State and action encoding for Red7 AlphaZero.

State encoding: 208-dim float32 vector
Action encoding: 2500-dim space
"""

from __future__ import annotations
import numpy as np
from typing import List, TYPE_CHECKING

from game.cards import Card, Color, make_deck
from game.rules import qualifying_cards, is_winning
from game.actions import Action, legal_actions, FORFEIT

if TYPE_CHECKING:
    from game.state import GameState

# --------------------------------------------------------------------------- #
# Card index: (number-1)*7 + color.value  →  0..48
# --------------------------------------------------------------------------- #

_DECK   = sorted(make_deck(), key=lambda c: ((c.number - 1) * 7 + c.color.value))
_CARD_IDX = {c: (c.number - 1) * 7 + c.color.value for c in _DECK}

OBS_DIM    = 208
ACTION_DIM = 2500


def card_index(card: Card) -> int:
    return (card.number - 1) * 7 + card.color        # Color is an IntEnum: no .value descriptor call


def encode_card_set(cards: List[Card]) -> np.ndarray:
    """Binary 49-dim vector: 1 if card is present, 0 otherwise."""
    vec = np.zeros(49, dtype=np.float32)
    for c in cards:
        vec[card_index(c)] = 1.0
    return vec


def encode_state(state: 'GameState', pov: int) -> np.ndarray:
    """
    Encode game state from pov player's perspective.
    Returns (208,) float32 vector.

    Layout:
      [0:49]    My hand
      [49:98]   My palette
      [98:147]  Opponent palette
      [147:196] Current canvas top card
      [196:203] Current rule one-hot (Color.value as index)
      [203]     My score / 40.0
      [204]     Opponent score / 40.0
      [205]     My hand size / 7.0
      [206]     Opponent hand size / 7.0
      [207]     Draw deck size / 49.0
    """
    opp = 1 - pov
    vec = np.zeros(OBS_DIM, dtype=np.float32)

    vec[0:49]    = encode_card_set(state.hands[pov])
    vec[49:98]   = encode_card_set(state.palettes[pov])
    vec[98:147]  = encode_card_set(state.palettes[opp])
    vec[147:196] = encode_card_set([state.canvas[-1]])

    rule_idx = state.current_rule().value   # 0..6
    vec[196 + rule_idx] = 1.0

    vec[203] = state.scores[pov] / 40.0
    vec[204] = state.scores[opp] / 40.0
    vec[205] = len(state.hands[pov]) / 7.0
    vec[206] = len(state.hands[opp]) / 7.0
    vec[207] = len(state.draw_deck) / 49.0

    return vec


# --------------------------------------------------------------------------- #
# Action encoding
# --------------------------------------------------------------------------- #
#
# forfeit:          index 0
# palette(card):    index 1 + card_idx          (cards 0..48 → indices 1..49)
# canvas(card):     index 50 + card_idx         (indices 50..98)
# palette_canvas:   index 99 + p_idx*49 + c_idx (indices 99..2547)
#
# Total: 1 + 49 + 49 + 49*49 = 2500

def action_to_index(action: Action) -> int:
    if action.action_type == 'forfeit':
        return 0
    if action.action_type == 'palette':
        return 1 + card_index(action.hand_card)
    if action.action_type == 'canvas':
        return 50 + card_index(action.hand_card)
    if action.action_type == 'palette_canvas':
        p_idx = card_index(action.hand_card)
        c_idx = card_index(action.canvas_card)
        return 99 + p_idx * 49 + c_idx
    raise ValueError(f"Unknown action type: {action.action_type}")


def index_to_action(idx: int) -> Action:
    if idx == 0:
        return FORFEIT
    if 1 <= idx <= 49:
        card_idx = idx - 1
        return Action('palette', hand_card=_idx_to_card(card_idx))
    if 50 <= idx <= 98:
        card_idx = idx - 50
        return Action('canvas', hand_card=_idx_to_card(card_idx))
    if 99 <= idx < 2500:
        offset = idx - 99
        p_idx  = offset // 49
        c_idx  = offset %  49
        return Action('palette_canvas',
                      hand_card=_idx_to_card(p_idx),
                      canvas_card=_idx_to_card(c_idx))
    raise ValueError(f"Action index out of range: {idx}")


def _idx_to_card(idx: int) -> Card:
    number = idx // 7 + 1
    color  = Color(idx % 7)
    return Card(number, color)


def legal_action_mask(state: 'GameState', pov: int) -> np.ndarray:
    """
    Return bool array of shape (2500,): True at indices of legal actions.
    """
    mask = np.zeros(ACTION_DIM, dtype=bool)
    for action in legal_actions(state):
        mask[action_to_index(action)] = True
    return mask


class ActionEncoder:
    """Convenience wrapper exposing encode/decode as methods."""

    def action_to_index(self, action: Action) -> int:
        return action_to_index(action)

    def index_to_action(self, idx: int) -> Action:
        return index_to_action(idx)

    def legal_action_mask(self, state: 'GameState', pov: int) -> np.ndarray:
        return legal_action_mask(state, pov)
