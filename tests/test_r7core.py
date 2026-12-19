"""The Rust core (r7core) must play exactly the same game as the Python engine: rules, legal moves, step,
observation, determinization. (The search itself is checked statistically in test_r7core_search.py.)"""
import random
import numpy as np
import pytest

r7core = pytest.importorskip("r7core")

from game.cards import make_deck, Color, Card
from game.rules import qualifying_cards, is_winning_reference
from game.engine import new_game, new_round, step
from game.actions import legal_actions_reference, legal_actions
from neural.encoder import encode_state, action_to_index, card_index


def cid(c: Card) -> int:
    return (c.number - 1) * 7 + int(c.color)


def mask(cards) -> int:
    m = 0
    for c in cards:
        m |= 1 << cid(c)
    return m


def to_rust(s) -> "r7core.RState":
    return r7core.RState(
        [mask(s.hands[0]), mask(s.hands[1])], [mask(s.palettes[0]), mask(s.palettes[1])],
        [mask(s.score_piles[0]), mask(s.score_piles[1])], cid(s.canvas[-1]), mask(s.canvas[1:]),
        [cid(c) for c in s.draw_deck], list(s.active), s.current_player, list(s.scores),
        s.round_over, s.game_over, -1 if s.game_winner is None else s.game_winner)


def assert_same(s, r, ctx=""):
    hands, pals, piles, top, cset, deck, active, cur, scores, ro, go, gw = r.parts()
    assert hands == [mask(s.hands[0]), mask(s.hands[1])], ctx
    assert pals == [mask(s.palettes[0]), mask(s.palettes[1])], ctx
    assert piles == [mask(s.score_piles[0]), mask(s.score_piles[1])], ctx
    assert top == cid(s.canvas[-1]) and cset == mask(s.canvas[1:]), ctx
    assert deck == [cid(c) for c in s.draw_deck], ctx
    assert active == list(s.active) and cur == s.current_player and scores == list(s.scores), ctx
    assert ro == s.round_over and go == s.game_over and gw == (-1 if s.game_winner is None else s.game_winner), ctx


def test_summary_and_qualifying_match_python_on_random_palettes():
    rng = random.Random(1)
    deck = make_deck()
    for _ in range(40_000):
        n = rng.randint(0, 12)
        pal = rng.sample(deck, n)
        rule = rng.choice(list(Color))
        q = qualifying_cards(pal, rule)
        cnt, best = r7core.summary(mask(pal), int(rule))
        assert cnt == len(q), (pal, rule)
        if q:
            assert best == max(cid(c) for c in q), (pal, rule)
        assert r7core.qualifying(mask(pal), int(rule)) == mask(q), (pal, rule, q)


def test_legal_moves_match_python_reference_on_random_hands():
    rng = random.Random(2)
    deck = make_deck()
    for _ in range(8_000):
        h, a, b = rng.randint(0, 7), rng.randint(0, 6), rng.randint(0, 6)
        cards = rng.sample(deck, h + a + b)
        hand, mine, opp = cards[:h], cards[h:h + a], cards[h + a:]
        rule = rng.choice(list(Color))
        got = r7core.legal_moves(mask(hand), mask(mine), mask(opp), int(rule))
        s = new_game(seed=1)
        s.current_player = 0
        s.hands[0], s.palettes[0], s.palettes[1] = list(hand), list(mine), list(opp)
        s.canvas = [Card(7, Color.RED), Card(1, rule)]
        ref = [action_to_index(x) for x in legal_actions_reference(s)]
        assert sorted(got) == sorted(ref), (hand, mine, opp, rule)


def test_step_obs_legal_match_python_along_random_games():
    rng = random.Random(3)
    n = 0
    for g in range(80):
        s = new_game(seed=100 + g)
        while not s.game_over:
            while not s.round_over:
                r = to_rust(s)
                assert_same(s, r, "before")
                assert sorted(r.legal()) == sorted(action_to_index(a) for a in legal_actions(s))
                for pov in (0, 1):
                    assert np.array_equal(r.obs(pov), encode_state(s, pov))
                acts = legal_actions(s)
                a = rng.choice(acts)
                s = step(s, a)
                r2 = r.step(action_to_index(a))
                assert_same(s, r2, f"after {a}")
                n += 1
            if s.game_over:
                break
            s = new_round(existing_state=s, seed=rng.randint(0, 2**31))
    assert n > 2000


def test_determinize_keeps_what_the_mover_sees():
    rng = random.Random(4)
    for g in range(40):
        s = new_game(seed=500 + g)
        for _ in range(rng.randint(0, 14)):
            if s.round_over:
                break
            s = step(s, rng.choice(legal_actions(s)))
        if s.round_over:
            continue
        r = to_rust(s)
        me, opp = s.current_player, 1 - s.current_player
        for seed in range(5):
            w = r.determinize(seed)
            hands, pals, piles, top, cset, deck, active, cur, scores, *_ = w.parts()
            hands0, pals0, piles0, top0, cset0, deck0, *_ = r.parts()
            assert hands[me] == hands0[me] and pals == pals0 and piles == piles0 and top == top0 and cset == cset0
            assert bin(hands[opp]).count("1") == bin(hands0[opp]).count("1")
            hidden0 = hands0[opp] | sum(1 << c for c in deck0)
            hidden1 = hands[opp] | sum(1 << c for c in deck)
            # the hidden pool is the same set of cards, except that the reference card (stored as Red 7) is excluded from 'known'
            assert hidden0 == hidden1
            assert hands[opp] & sum(1 << c for c in deck) == 0
            assert sorted(w.legal()) == sorted(r.legal())


def test_new_game_is_a_valid_deal():
    for seed in range(200):
        r = r7core.RState.new_game(seed)
        hands, pals, piles, top, cset, deck, active, cur, scores, ro, go, gw = r.parts()
        allc = hands[0] | hands[1] | pals[0] | pals[1] | sum(1 << c for c in deck)
        assert allc == (1 << 49) - 1 and len(deck) == 33 and bin(hands[0]).count("1") == 7 and bin(hands[1]).count("1") == 7
        c0, c1 = pals[0].bit_length() - 1, pals[1].bit_length() - 1
        assert cur == (1 if c0 > c1 else 0) and top == 48 and not ro and not go
