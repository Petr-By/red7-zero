"""The speed-ups in game/rules.py and game/actions.py must not change a single answer."""
import random

from game.cards import make_deck, Color
from game.engine import new_game, step
from game.rules import is_winning, is_winning_reference
from game.actions import legal_actions, legal_actions_reference


def test_is_winning_matches_reference_on_random_palettes():
    rng = random.Random(1)
    deck = make_deck()
    for _ in range(60_000):
        a, b = rng.randint(0, 7), rng.randint(0, 7)
        cards = rng.sample(deck, a + b)
        mine, opp = cards[:a], cards[a:]
        rule = rng.choice(list(Color))
        assert is_winning(mine, opp, rule) == is_winning_reference(mine, opp, rule), (mine, opp, rule)


def test_legal_actions_match_reference_along_random_games():
    rng = random.Random(2)
    n = 0
    for g in range(60):
        s = new_game(seed=g)
        while not s.game_over:
            while not s.round_over:
                fast, ref = legal_actions(s), legal_actions_reference(s)
                assert fast == ref, (s, fast, ref)
                n += 1
                s = step(s, rng.choice(fast))
            if s.game_over:
                break
            from game.engine import new_round
            s = new_round(existing_state=s, seed=rng.randint(0, 2**31))
    assert n > 1500
