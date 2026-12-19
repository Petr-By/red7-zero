"""Encoder round-trip tests."""

import numpy as np
import pytest
from game import Card, Color, new_game, make_deck
from game import RED, ORANGE, YELLOW, GREEN, BLUE, INDIGO, VIOLET
from game.actions import Action, legal_actions
from neural.encoder import (encode_card_set, encode_state, action_to_index,
                             index_to_action, legal_action_mask, ActionEncoder,
                             OBS_DIM, ACTION_DIM, card_index, FORFEIT)
from neural.encoder import FORFEIT as _FORFEIT


def test_encode_decode_card_set_roundtrip():
    cards = [Card(7, RED), Card(3, VIOLET), Card(1, INDIGO)]
    vec   = encode_card_set(cards)
    assert vec.shape == (49,)
    assert int(vec.sum()) == 3
    for c in cards:
        idx = (c.number - 1) * 7 + c.color.value
        assert vec[idx] == 1.0


def test_encode_state_shape():
    state = new_game(seed=0)
    enc   = encode_state(state, pov=0)
    assert enc.shape == (OBS_DIM,)
    assert enc.dtype == np.float32


def test_encode_state_pov_symmetry():
    """Encoding from pov=0 vs pov=1 should differ."""
    state = new_game(seed=0)
    enc0  = encode_state(state, pov=0)
    enc1  = encode_state(state, pov=1)
    assert not np.array_equal(enc0, enc1)


def test_scores_normalized():
    state = new_game(seed=0)
    state.scores = [35, 15]
    enc = encode_state(state, pov=0)
    assert 0.0 <= enc[203] <= 1.0   # my score
    assert 0.0 <= enc[204] <= 1.0   # opp score
    assert abs(enc[203] - 35/40.0) < 1e-5
    assert abs(enc[204] - 15/40.0) < 1e-5


def test_action_index_roundtrip_forfeit():
    a   = Action('forfeit')
    idx = action_to_index(a)
    a2  = index_to_action(idx)
    assert a == a2
    assert idx == 0


def test_action_index_roundtrip_palette():
    for card in [Card(7, RED), Card(1, VIOLET), Card(4, GREEN)]:
        a   = Action('palette', hand_card=card)
        idx = action_to_index(a)
        a2  = index_to_action(idx)
        assert a == a2
        assert 1 <= idx <= 49


def test_action_index_roundtrip_canvas():
    for card in [Card(7, RED), Card(1, VIOLET)]:
        a   = Action('canvas', hand_card=card)
        idx = action_to_index(a)
        a2  = index_to_action(idx)
        assert a == a2
        assert 50 <= idx <= 98


def test_action_index_roundtrip_palette_canvas():
    a   = Action('palette_canvas', hand_card=Card(7, RED), canvas_card=Card(3, BLUE))
    idx = action_to_index(a)
    a2  = index_to_action(idx)
    assert a == a2
    assert 99 <= idx < 2500


def test_legal_action_mask_matches_legal_actions():
    enc   = ActionEncoder()
    state = new_game(seed=5)
    legal = legal_actions(state)
    mask  = enc.legal_action_mask(state, state.current_player)
    legal_indices  = {enc.action_to_index(a) for a in legal}
    mask_indices   = set(np.where(mask)[0].tolist())
    assert legal_indices == mask_indices


def test_rule_one_hot_in_encoding():
    """Rule one-hot at positions 196-202 should match current rule."""
    state = new_game(seed=0)
    rule  = state.current_rule()
    enc   = encode_state(state, pov=0)
    rule_slice = enc[196:203]
    assert rule_slice.sum() == 1.0
    assert rule_slice[rule.value] == 1.0
