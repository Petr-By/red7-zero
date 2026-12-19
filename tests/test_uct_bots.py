"""Tests for evaluation/uct_bots.py (no torch needed)."""
import random
from game.engine import new_game, step, play_full_game
from game.actions import legal_actions
from evaluation.bots import RandomBot
from evaluation.uct_bots import UCTBot, determinize


def _some_states():
    for seed in range(12):
        s = new_game(seed=seed)
        rng = random.Random(seed)
        for _ in range(rng.randint(0, 6)):
            if s.round_over:
                break
            acts = [a for a in legal_actions(s) if a.action_type != "forfeit"]
            if not acts:
                break
            s = step(s, rng.choice(acts))
        if not s.round_over:
            yield s


def test_determinize_keeps_public_info_and_the_unknown_set():
    for s in _some_states():
        me, opp = s.current_player, 1 - s.current_player
        w = determinize(s, random.Random(1))
        assert w.hands[me] == s.hands[me]
        assert w.palettes == s.palettes and w.canvas == s.canvas
        assert len(w.hands[opp]) == len(s.hands[opp]) and len(w.draw_deck) == len(s.draw_deck)
        assert set(w.hands[opp] + w.draw_deck) == set(s.hands[opp] + s.draw_deck)  # same unknown cards


def test_fair_bot_cannot_see_hidden_cards():
    """Swap an opponent-hand card with a draw-deck card: a fair bot must decide identically."""
    for s in _some_states():
        opp = 1 - s.current_player
        if not s.hands[opp] or not s.draw_deck:
            continue
        t = s.copy()
        t.hands[opp][0], t.draw_deck[0] = t.draw_deck[0], t.hands[opp][0]
        a = UCTBot(sims=20, mode="fair", determinizations=4, seed=5).choose_action(s, legal_actions(s))
        b = UCTBot(sims=20, mode="fair", determinizations=4, seed=5).choose_action(t, legal_actions(t))
        assert a == b


def test_choose_action_is_legal():
    for s in _some_states():
        acts = legal_actions(s)
        for mode in ("true", "true_split", "fair"):
            assert UCTBot(sims=20, mode=mode, seed=1).choose_action(s, acts) in acts


def test_cheating_uct_beats_random():
    wins = 0
    for i in range(12):
        bot, rnd = UCTBot(sims=30, mode="true", seed=i), RandomBot(seed=i)
        r = play_full_game(bot, rnd, seed=i) if i % 2 == 0 else play_full_game(rnd, bot, seed=i)
        wins += r["winner"] == (0 if i % 2 == 0 else 1)
    assert wins >= 10
