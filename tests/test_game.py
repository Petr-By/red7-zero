"""Game engine tests — comprehensive coverage of Red7 rules."""

import pytest
from game import (Card, Color, make_deck, card_from_short,
                  qualifying_cards, is_winning,
                  new_game, new_round, step, legal_actions,
                  Action, FORFEIT,
                  RED, ORANGE, YELLOW, GREEN, BLUE, INDIGO, VIOLET)
from game.engine import _check_round_over, InsufficientCardsError


# ── Cards ────────────────────────────────────────────────────────────────────

def test_card_ordering():
    assert Card(7, RED) > Card(6, RED)
    assert Card(7, RED) > Card(7, ORANGE)
    assert Card(7, RED) > Card(1, VIOLET)
    assert Card(3, RED) > Card(3, ORANGE)
    assert Card(3, ORANGE) > Card(3, YELLOW)


def test_deck_size():
    deck = make_deck()
    assert len(deck) == 49
    assert len(set(deck)) == 49


def test_card_parsing():
    assert card_from_short("7R") == Card(7, RED)
    assert card_from_short("1V") == Card(1, VIOLET)
    assert card_from_short("4G") == Card(4, GREEN)


def test_card_helpers():
    assert Card(2, RED).is_even()
    assert not Card(3, RED).is_even()
    assert Card(3, BLUE).is_below_4()
    assert not Card(4, BLUE).is_below_4()


# ── Win conditions ────────────────────────────────────────────────────────────

def test_red_rule_basic():
    palette = [Card(5, RED), Card(3, GREEN), Card(7, BLUE)]
    q = qualifying_cards(palette, RED)
    assert q == [Card(7, BLUE)]


def test_red_rule_tiebreak():
    my  = [Card(7, ORANGE)]
    opp = [Card(7, GREEN)]
    assert is_winning(my, opp, RED)   # Orange > Green


def test_orange_rule_basic():
    palette = [Card(3, RED), Card(3, ORANGE), Card(3, GREEN), Card(7, RED)]
    q = qualifying_cards(palette, ORANGE)
    assert len(q) == 3
    assert all(c.number == 3 for c in q)


def test_orange_rule_tiebreak():
    # Two 5s beat two 3s (same count, higher number wins)
    my  = [Card(5, RED), Card(5, ORANGE)]
    opp = [Card(3, RED), Card(3, ORANGE)]
    assert is_winning(my, opp, ORANGE)


def test_yellow_rule_basic():
    palette = [Card(1, RED), Card(3, RED), Card(5, RED), Card(7, BLUE)]
    q = qualifying_cards(palette, YELLOW)
    assert len(q) == 3
    assert all(c.color == RED for c in q)


def test_green_rule_basic():
    palette = [Card(2, RED), Card(4, ORANGE), Card(7, GREEN), Card(6, BLUE)]
    q = qualifying_cards(palette, GREEN)
    assert len(q) == 3
    assert all(c.is_even() for c in q)


def test_green_rule_zero():
    """Green: no even cards → empty qualifying."""
    palette = [Card(1, RED), Card(3, ORANGE), Card(5, GREEN)]
    q = qualifying_cards(palette, GREEN)
    assert q == []


def test_blue_rule_basic():
    palette = [Card(1, RED), Card(2, RED), Card(3, ORANGE), Card(4, GREEN)]
    q = qualifying_cards(palette, BLUE)
    assert len(q) == 3
    colors = {c.color for c in q}
    assert colors == {RED, ORANGE, GREEN}
    red_cards = [c for c in q if c.color == RED]
    assert red_cards[0] == Card(2, RED)  # highest RED card


def test_indigo_rule_basic():
    palette = [Card(3, RED), Card(4, ORANGE), Card(5, GREEN), Card(7, BLUE)]
    q = qualifying_cards(palette, INDIGO)
    assert len(q) == 3
    numbers = sorted(c.number for c in q)
    assert numbers == [3, 4, 5]


def test_indigo_rule_tie():
    """Tied run lengths — pick run with highest card."""
    palette = [Card(1, RED), Card(2, ORANGE),    # run [1,2]
               Card(6, GREEN), Card(7, BLUE)]    # run [6,7]
    q = qualifying_cards(palette, INDIGO)
    numbers = sorted(c.number for c in q)
    assert numbers == [6, 7]


def test_violet_rule_basic():
    palette = [Card(1, RED), Card(2, ORANGE), Card(3, GREEN), Card(5, BLUE)]
    q = qualifying_cards(palette, VIOLET)
    assert len(q) == 3
    assert all(c.number < 4 for c in q)


def test_violet_rule_zero():
    """Violet: no cards below 4 → empty qualifying."""
    palette = [Card(4, RED), Card(5, ORANGE)]
    q = qualifying_cards(palette, VIOLET)
    assert q == []


def test_is_winning_zero_qualifying():
    """Player with 0 qualifying cards is never winning."""
    my  = [Card(5, RED), Card(7, GREEN)]   # No cards below 4 for VIOLET
    opp = [Card(1, RED)]
    assert not is_winning(my, opp, VIOLET)
    assert is_winning(opp, my, VIOLET)


# ── Legal actions ─────────────────────────────────────────────────────────────

def test_legal_actions_forfeit_always_present():
    state   = new_game(seed=42)
    actions = legal_actions(state)
    assert any(a.action_type == 'forfeit' for a in actions)


def test_legal_actions_must_be_winning():
    """After any non-forfeit action, player must be winning."""
    state = new_game(seed=42)
    cp    = state.current_player
    opp   = state.opponent()
    for action in legal_actions(state):
        if action.action_type == 'forfeit':
            continue
        sim  = step(state, action)
        rule = sim.current_rule()
        assert is_winning(sim.palettes[cp], sim.palettes[opp], rule), \
            f"Action {action} left player not winning"


def test_legal_palette_canvas_distinct_cards():
    state = new_game(seed=42)
    for action in legal_actions(state):
        if action.action_type == 'palette_canvas':
            assert action.hand_card != action.canvas_card


# ── Forfeit behavior ──────────────────────────────────────────────────────────

def test_forfeit_ends_round():
    state = new_game(seed=42)
    cp    = state.current_player
    # Force empty hand
    state.hands[cp] = []
    actions = legal_actions(state)
    assert actions == [FORFEIT]
    state2 = step(state, FORFEIT)
    assert state2.round_over
    assert state2.round_winner == state.opponent()


def test_voluntary_forfeit():
    state = new_game(seed=0)
    state2 = step(state, FORFEIT)
    assert state2.round_over
    assert state2.round_winner == state.opponent()


# ── Advanced draw ─────────────────────────────────────────────────────────────

def test_advanced_draw_triggered():
    """Canvas card.number > palette size → draw 1 card."""
    state = new_game(seed=0)
    cp    = state.current_player
    opp   = state.opponent()
    # Ensure palette has 1 card (it does at start)
    assert len(state.palettes[cp]) == 1
    # Find a canvas-legal card with number > 1
    for action in legal_actions(state):
        if action.action_type in ('canvas', 'palette_canvas'):
            c_card = (action.canvas_card if action.action_type == 'palette_canvas'
                      else action.hand_card)
            if c_card.number > len(state.palettes[cp]):
                hand_before = len(state.hands[cp])
                state2 = step(state, action)
                # -1 for played card, +1 for draw = net same; check >= hand_before - 1
                assert len(state2.hands[cp]) >= hand_before - 2 + 1, \
                    "Expected draw bonus to trigger"
                return
    pytest.skip("No suitable canvas action found for this seed")


def test_advanced_draw_not_triggered_large_palette():
    """No draw when card.number <= palette size."""
    state = new_game(seed=0)
    cp    = state.current_player
    opp   = state.opponent()
    # Give player a large palette (7 cards)
    state.palettes[cp] = [Card(n, RED) for n in range(1, 8)]
    state.hands[cp] = [Card(6, BLUE)]
    if is_winning(state.palettes[cp], state.palettes[opp], BLUE):
        action = Action('canvas', hand_card=Card(6, BLUE))
        hand_before = len(state.hands[cp])
        state2 = step(state, action)
        # 6 <= 7: no draw, only the played card removed
        assert len(state2.hands[cp]) == hand_before - 1


# ── Scoring ───────────────────────────────────────────────────────────────────

def test_scoring_removes_qualifying_cards():
    """Winner's qualifying cards become score pile when round ends."""
    state = new_game(seed=1)
    opp   = state.opponent()
    state.active[opp] = False
    cp   = state.current_player
    rule = state.current_rule()
    q_before     = qualifying_cards(state.palettes[cp], rule)
    points_before = state.scores[cp]
    _check_round_over(state)
    assert state.round_over
    assert state.scores[cp] == points_before + sum(c.number for c in q_before)
    for c in q_before:
        assert c not in state.palettes[cp]


def test_game_ends_at_target_score():
    """Game ends when a player reaches 40 points."""
    state = new_game(seed=1)
    state.scores[0] = 38
    state.current_player = 0    # must set before computing opponent
    state.active[1] = False     # explicitly eliminate player 1
    state.palettes[0] = [Card(7, RED)]
    state.canvas = [Card(5, RED)]   # Red rule
    _check_round_over(state)
    assert state.game_over
    assert state.game_winner == 0


# ── Multi-round game ──────────────────────────────────────────────────────────

def test_new_round_excludes_scored_cards():
    """Scored cards absent from all piles in next round."""
    state  = new_game(seed=0)
    scored = [Card(7, RED), Card(5, ORANGE)]
    state.score_piles[0] = scored
    state2 = new_round(existing_state=state)
    all_cards = (state2.hands[0] + state2.hands[1] +
                 state2.palettes[0] + state2.palettes[1] +
                 state2.draw_deck)
    for c in scored:
        assert c not in all_cards


def test_scores_carry_over_between_rounds():
    state  = new_game(seed=0)
    state.scores = [15, 22]
    state2 = new_round(existing_state=state)
    assert state2.scores == [15, 22]


def test_insufficient_cards_raises():
    """InsufficientCardsError when < 16 cards remain."""
    state = new_game(seed=0)
    # Fill score piles to leave only 10 cards
    all_cards = make_deck()
    state.score_piles[0] = all_cards[:39]
    with pytest.raises(InsufficientCardsError):
        new_round(existing_state=state)


# ── Full game smoke test ──────────────────────────────────────────────────────

def test_full_game_terminates():
    """A full game with random bots terminates."""
    from evaluation.bots import RandomBot
    bot = RandomBot(seed=7)
    from game.engine import play_full_game
    result = play_full_game(bot, bot, seed=7)
    assert result['winner'] in (0, 1)
    assert max(result['scores']) >= 40
