"""Full rules (r7core FGame, r7core/src/full.rs): invariants and one scenario per rule."""
import random
import numpy as np
import pytest

r7core = pytest.importorskip("r7core")
if not hasattr(r7core, "FGame"):
    pytest.skip("r7core without full rules", allow_module_level=True)
G = r7core.FGame
COL = {"V": 0, "I": 1, "B": 2, "G": 3, "Y": 4, "O": 5, "R": 6}
MAIN, A7, A5, A1, CANVAS = 0, 1, 2, 3, 4


def c(s):                       # "R7" -> card id
    return (int(s[1]) - 1) * 7 + COL[s[0]]


def C(*xs):
    return [c(x) for x in xs]


pal = lambda x: 1 + c(x)
can = lambda x: 50 + c(x)
END = 99
a7c = lambda x: 100 + c(x)
a7d = lambda x: 149 + c(x)
a5 = lambda x: 198 + c(x)
a1 = lambda x: 247 + c(x)


def play_random(seed, actions=True, check_det=False):
    rng = random.Random(seed)
    s = G.new_game(seed, actions=actions)
    steps = 0
    while not s.game_over:
        while not s.round_over:
            s.check_cards()
            lg = s.legal()
            assert lg, "no legal move"
            if check_det:
                w = s.determinize(rng.randrange(1 << 30))
                w.check_cards()
                assert w.legal() == lg, "legal moves depend on hidden cards"
                assert w.hand(s.cur) == s.hand(s.cur) and w.known_top() == s.known_top()
                assert len(w.hand(1 - s.cur)) == len(s.hand(1 - s.cur))
                assert np.array_equal(w.obs(s.cur), s.obs(s.cur))
            cur, a = s.cur, rng.choice(lg)
            s = s.step(a)
            if not s.round_over and s.phase != MAIN:
                assert s.cur == cur, "the mover changed in the middle of a turn"
            if not actions:
                assert s.phase in (MAIN, CANVAS)
            steps += 1
        s.check_cards()
        if not s.game_over:
            s = s.next_round(rng.randrange(1 << 30))
    return s, steps


def test_random_games_keep_every_card_once():
    for seed in range(150):
        s, steps = play_random(seed)
        assert s.game_over and steps > 0
        assert max(s.scores) >= 40 or s.insufficient


def test_no_hidden_information_leak():
    for seed in range(40):
        play_random(1000 + seed, check_det=True)


def test_actions_off_has_no_action_phases():
    for seed in range(30):
        play_random(2000 + seed, actions=False)


def test_three_draws_a_card():
    s = G.custom(hands=[C("Y3", "V1"), C("G2")], pals=[C("B2"), C("R1")], deck=C("O6", "I4"), cur=0)
    t = s.step(pal("Y3"))                      # red rule: 3Y beats 1R -> winning, draws O6
    assert c("O6") in t.hand(0) and t.phase == CANVAS and t.deck_size == 1
    t = t.step(END)
    assert t.cur == 1 and t.phase == MAIN


def test_five_plays_another_card_and_chains():
    s = G.custom(hands=[C("G5", "Y3", "V2"), C("I2")], pals=[C("B1"), C("R2")], deck=C("O6"), cur=0)
    t = s.step(pal("G5"))
    assert t.phase == A5 and set(t.legal()) == {a5("Y3"), a5("V2")}
    u = t.step(a5("Y3"))                       # the extra card is a 3: its action draws O6
    assert c("Y3") in u.palette(0) and c("O6") in u.hand(0) and u.phase == CANVAS


def test_seven_moves_a_palette_card_to_canvas_or_deck_top():
    # rule Red. player 0 palette B6 after playing R7... play G7 then move B6
    s = G.custom(hands=[C("G7", "V1"), C("I3")], pals=[C("B6"), C("R5")], deck=C("O1", "Y2"), cur=0)
    t = s.step(pal("G7"))                      # palette G7 B6 vs R5 under Red: winning
    assert t.phase == A7
    lg = set(t.legal())
    assert a7d("B6") in lg and a7c("G7") not in lg and a7d("G7") not in lg   # the 7 may not move itself
    # B6 to the canvas -> rule Blue: palette {G7} (1 colour) vs {R5} (1 colour), G7 higher -> winning -> legal
    assert a7c("B6") in lg
    u = t.step(a7d("B6"))
    assert u.known_top() == [c("B6")] and u.phase == CANVAS
    o = u.obs(1)                               # public: the opponent sees the known top card
    assert o[213 + c("B6")] == 1.0
    w = u.step(END)
    assert w.cur == 1


def test_seven_to_canvas_must_win_the_new_rule():
    # player 0: palette B1 + plays V7; opponent R6. moving B1 to canvas -> rule Blue: {V7} 1 colour vs {R6} 1 colour,
    # R6 vs V7: V7 higher number -> winning. moving to canvas a card whose colour rule we lose is not offered.
    s = G.custom(hands=[C("V7", "G2"), C("I3")], pals=[C("Y1"), C("R6", "O6")], deck=C("O1"), cur=0)
    t = s.step(pal("V7"))
    lg = set(t.legal())
    # Y1 -> canvas = Yellow (most of one colour): {V7} 1 vs {R6,O6} 1 each, best colour R with R6; V7 > R6 -> win
    assert a7c("Y1") in lg and a7d("Y1") in lg


def test_one_takes_opponent_card_only_if_they_have_at_least_as_many():
    s = G.custom(hands=[C("Y1", "V2"), C("I3")], pals=[C("R7"), C("B2", "G4")], deck=C("O1"), cur=0)
    t = s.step(pal("Y1"))                      # my palette 2 cards, opponent 2 -> allowed
    assert t.phase == A1 and set(t.legal()) == {a1("B2"), a1("G4")}
    u = t.step(a1("G4"))
    assert c("G4") not in u.palette(1) and u.known_top() == [c("G4")]
    s2 = G.custom(hands=[C("Y1", "V2"), C("I3")], pals=[C("R7", "O2"), C("B2", "G4")], deck=C("O1"), cur=0)
    t2 = s2.step(pal("Y1"))                    # my palette 3 > opponent 2 -> no action
    assert t2.phase == CANVAS


def test_draw_bonus_on_canvas_discard():
    s = G.custom(hands=[C("G4", "V1"), C("I3")], pals=[C("G2", "B2"), C("R7")], deck=C("O1", "Y5"), cur=0)
    t = s.step(can("G4"))                      # Green: {G2,B2} 2 evens vs R7 none -> win; 4 > 2 palette -> draw
    assert c("O1") in t.hand(0) and t.cur == 1
    s = G.custom(hands=[C("G2", "V1"), C("I3")], pals=[C("G4", "B2"), C("R7")], deck=C("O1"), cur=0)
    t = s.step(can("G2"))                      # 2 is not > 2 -> no draw
    assert c("O1") not in t.hand(0)


def test_losing_at_end_of_turn_eliminates_and_scores():
    s = G.custom(hands=[C("I5"), C("I3")], pals=[C("B2"), C("R7", "O6")], deck=C("O1"), cur=0)
    assert set(s.legal()) == {0}               # neither Red nor Indigo can be won: only forfeit
    t = s.step(0)
    assert t.round_over and t.scores == (0, 7)  # opponent scores its highest card (Red)


def test_palette_card_offered_only_if_turn_can_end_winning():
    # Red rule, opponent R7. Our hand: G2 (no way to win) and Y3 (a 3 draws: maybe -> offered)
    s = G.custom(hands=[C("G2", "Y3"), C("I3")], pals=[C("B1"), C("R7")], deck=C("O1"), cur=0)
    lg = set(s.legal())
    assert pal("G2") not in lg and pal("Y3") in lg and 0 in lg


def test_search_runs_and_does_not_leak():
    s = G.new_game(5)
    srch = r7core.FSearcher(sims=64, k=2, temp=0.0, noise=False, seed=1)
    obs, lg = srch.begin(s)
    assert len(obs) == 458
    n = 0
    while True:
        pri = np.full(len(lg), 1.0 / len(lg), np.float32)
        nxt = srch.answer(pri, 0.0)
        n += 1
        if nxt is None:
            break
        obs, lg = nxt
    idx, pol, leaks = srch.result()
    assert leaks == 0 and abs(sum(pol) - 1) < 1e-5 and n > 1


def test_obs_out_of_play_blocks():
    """409 inputs: 311-359 canvas cards under the top card, 360-408 score piles; first 311 unchanged."""
    import random
    rng = random.Random(3)
    g = r7core.FGame.new_game(5)
    for _ in range(4000):
        if g.game_over: break
        if g.round_over:
            g = g.next_round(rng.randrange(1 << 62)); continue
        o = np.asarray(g.obs(g.cur))
        under = set(g.canvas_cards()) - ({g.canvas_top} if g.canvas_top is not None else set())
        assert set(np.flatnonzero(o[311:360])) == under
        assert set(np.flatnonzero(o[360:409])) == set(g.pile(0)) | set(g.pile(1))
        g = g.step(rng.choice(g.legal()))


def test_warm_start_padding_keeps_outputs():
    """A 311-input net, padded with zero weights to 409 inputs, gives the same outputs on the 409 observation."""
    import torch
    from neural.network import Red7Net
    torch.manual_seed(0)
    old = Red7Net(obs_size=311, action_size=296, hidden=64, num_blocks=2).eval()
    new = Red7Net(obs_size=409, action_size=296, hidden=64, num_blocks=2).eval()
    sd = old.state_dict(); w = sd["input_block.0.weight"]
    sd["input_block.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 98)], 1)
    new.load_state_dict(sd)
    g = r7core.FGame.new_game(2)
    x = torch.from_numpy(np.asarray(g.obs(0), dtype=np.float32))[None]
    x[0, 311:] = 1.0                       # whatever the new inputs say, the padded net ignores them
    with torch.no_grad():
        a, b = old(x[:, :311]), new(x[:, :409])
    assert torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[1], b[1], atol=1e-5)


def test_seven_canvas_move_may_be_fixed_by_hand_discard():
    """Confirmed in play: a 7 may move a palette card to the canvas even if that leaves the player losing,
    when a hand discard afterwards makes them win. Position from a real game (16:09, 2026-10-19)."""
    C = {"violet": 0, "indigo": 1, "blue": 2, "green": 3, "yellow": 4, "orange": 5, "red": 6}
    c = lambda col, n: (n - 1) * 7 + C[col]
    hand = [c("yellow", 2), c("yellow", 6), c("blue", 7), c("indigo", 1), c("indigo", 4)]
    mine = [c("red", 7), c("yellow", 3), c("indigo", 7)]
    opp = [c("yellow", 7), c("blue", 2), c("blue", 6)]
    g, _ = r7core.FGame.from_view(hand, mine, opp, c("red", 5), [c("red", 5)], [], [], (10, 10), 5, 20,
                                  1, c("red", 7), [], 0, True)
    legal = g.legal()
    move_i7 = 100 + c("indigo", 7)                       # 7: indigo 7 -> canvas (rule indigo: we would be losing)
    assert move_i7 in legal and (100 + c("yellow", 3)) in legal
    after = g.step(move_i7)
    assert after.legal() == [50 + c("blue", 7)]          # only the hand discard that wins (rule blue) remains
    assert after.step(after.legal()[0]).winning(0)


def test_search_finds_better_move_with_tiny_prior():
    """Regression (recorded position): opponent has no cards, so the round ends after our move. Finish scores 3,
    discarding violet 1 (rule violet) scores 8. With a network prior of 1% for the discard and no root noise, the
    search used to never visit it (unvisited = 0 < the known +0.15 of Finish) and advised Finish at 100%."""
    C = {"violet": 0, "indigo": 1, "blue": 2, "green": 3, "yellow": 4, "orange": 5, "red": 6}
    c = lambda col, n: (n - 1) * 7 + C[col]
    mine = [c("orange", 1), c("yellow", 1), c("yellow", 2), c("green", 1), c("green", 4), c("violet", 3)]
    opp = [c("orange", 7), c("blue", 1), c("blue", 2), c("indigo", 1), c("violet", 2)]
    g, _ = r7core.FGame.from_view([c("violet", 1)], mine, opp, c("orange", 6), [c("orange", 6)], [], [], (7, 7), 0, 8,
                                  4, 0, [], 0, True)
    discard, finish = 50 + c("violet", 1), 99
    assert sorted(g.legal()) == sorted([discard, finish])
    s = r7core.FSearcher(sims=400, k=4, c_puct=1.0, temp=1.0, noise=False, seed=0)
    obs, lg = s.begin(g)
    while True:                                   # adversarial prior: 99% on whatever is not the discard
        pr = np.array([0.01 if a == discard else 0.99 for a in lg], np.float32); pr /= pr.sum()
        nxt = s.answer(pr, 0.0)
        if nxt is None: break
        obs, lg = nxt
    idx, pol, _ = s.result()
    assert int(idx[int(np.argmax(pol))]) == discard


def _combo_search(exact):
    C = {"violet": 0, "indigo": 1, "blue": 2, "green": 3, "yellow": 4, "orange": 5, "red": 6}
    c = lambda col, n: (n - 1) * 7 + C[col]
    hand = [c("red", 4), c("indigo", 4), c("violet", 5)]
    mine = [c("red", 6), c("green", 1), c("green", 3), c("blue", 3), c("indigo", 1)]
    opp = [c("red", 7), c("yellow", 3), c("yellow", 4), c("blue", 1), c("violet", 1), c("violet", 3)]
    g, _ = r7core.FGame.from_view(hand, mine, opp, c("yellow", 6), [c("yellow", 6)], [], [], (12, 12), 0, 12,
                                  0, 0, [], 0, True)
    # priors as the real network gave them: red 4 71% / violet 5 29% at the first decision, the winning discard
    # (indigo 4, rule indigo) only 0.2% at the third; every unfinished position valued 0
    real = {1 + c("red", 4): 0.71, 1 + c("violet", 5): 0.29, 0: 0.001, 50 + c("indigo", 4): 0.002}
    s = r7core.FSearcher(sims=1600, k=4, c_puct=1.0, temp=1.0, noise=False, seed=0, exact=exact)
    obs, lg = s.begin(g)
    while True:
        pr = np.array([real.get(a, 1.0) for a in lg], np.float32); pr /= pr.sum()
        nxt = s.answer(pr, 0.0)
        if nxt is None: break
        obs, lg = nxt
    idx, pol, _ = s.result()
    return int(idx[int(np.argmax(pol))]), 1 + c("violet", 5)


def test_search_finds_three_step_combo_in_own_turn():
    """Regression (recorded position): opponent has no cards; best is violet 5 -> (5) red 4 -> discard indigo 4
    (rule indigo, run 3-4-5-6: +18) instead of red 4 + finish (+10). The original search (exact=False) misses it."""
    best, violet5 = _combo_search(exact=True)
    assert best == violet5
    old, _ = _combo_search(exact=False)
    assert old != violet5                     # the test really discriminates


def test_one_and_seven_choices_must_keep_the_player_in():
    """Recorded position (round 1, rule Green). Online rule text: "You have played a 1 or a 7: you have to stay in the game. If you can't
    win this turn you have to undo." Hand G1 B1, palette I4 I7 V4 vs O1 O6 G7 B2 I3. After B1 the 1 may only take a
    card that leaves us winning (O6 or B2: their evens drop to 1 vs our 2), not G7/O1/I3 (the engine once advised G7)."""
    s = G.custom(hands=[C("G1", "B1"), C("R2", "Y4")], pals=[C("I4", "I7", "V4"), C("O1", "O6", "G7", "B2", "I3")],
                 deck=C("R1", "Y1"), cur=0, canvas_top=c("G2"))
    t = s.step(pal("B1"))
    assert t.phase == A1 and set(t.legal()) == {a1("O6"), a1("B2")}
    loose = G.new_game(0, stay_after_action=False)           # the old engine rule is still available
    assert loose is not None


def test_seven_deck_choice_must_keep_the_player_in():
    # palette Y1 B6 + G7 vs R5 under Red: G7 is highest -> winning whatever leaves; every deck choice keeps us in
    s = G.custom(hands=[C("G7", "V1"), C("I3")], pals=[C("B6", "Y1"), C("R5")], deck=C("O1", "Y2"), cur=0)
    t = s.step(pal("G7"))
    assert a7d("B6") in set(t.legal()) and a7d("Y1") in set(t.legal())


def test_drawn_known_card_stays_known_in_hand():
    """2026-10-23: a card drawn from the public deck top is known to both players. Re-deals (the honest search) must
    keep it in the drawer's hand; it stops being known once played."""
    # P0: hand Y3 V2, palette R7 (winning under Red). Deck top R1 is public (known=1). P0 plays Y3 -> draws R1.
    s = G.custom(hands=[C("Y3", "V2"), C("I3", "B2", "G2")], pals=[C("R7"), C("O2")], deck=C("R1", "O1", "Y1", "G1"),
                 cur=0, known=1)
    t = s.step(pal("Y3"))
    assert c("R1") in t.hand(0) and t.known_hand(0) == [c("R1")]
    u = t.step(END)                                   # P0 still winning (R7 highest) -> P1 to move
    assert u.cur == 1
    for seed in range(40):                            # P1's view: P0's hand is re-dealt but R1 stays
        w = u.determinize(seed)
        w.check_cards()
        assert c("R1") in w.hand(0) and len(w.hand(0)) == len(u.hand(0))
    # the known card stops being known once it leaves the hand: discard R1 to the canvas (rule stays Red)
    v = t.step(can("R1"))
    assert v.known_hand(0) == []


def test_from_view_keeps_opponents_known_cards():
    g, mismatch = G.from_view(C("Y3", "V2"), C("R7"), C("O2"), None, [], [], [], (0, 0), 3, 42, 0, 0, [], 7, True,
                              opp_known=C("G6"))
    assert mismatch == 0 and c("G6") in g.hand(1) and len(g.hand(1)) == 3
    for seed in range(40):
        w = g.determinize(seed)
        assert c("G6") in w.hand(1) and len(w.hand(1)) == 3


def test_obs_known_opponent_hand_block():
    """458 inputs: 409-457 = cards the opponent is known to hold (drawn from the public deck top)."""
    s = G.custom(hands=[C("Y3", "V2"), C("I3", "B2", "G2")], pals=[C("R7"), C("O2")], deck=C("R1", "O1", "Y1", "G1"),
                 cur=0, known=1)
    u = s.step(pal("Y3")).step(END)                  # P0 drew the public R1, P1 to move
    o1 = np.asarray(u.obs(1)); o0 = np.asarray(u.obs(0))
    assert list(np.flatnonzero(o1[409:458])) == [c("R1")]        # P1 knows P0 holds R1
    assert not o0[409:458].any()                                  # P0 knows nothing about P1's hand
    assert o0[c("R1")] == 1.0                                     # (P0 sees it in its own hand block)


def test_round_table_values_finished_rounds():
    """exp 044: with a round table set, a search with table=True values a finished round (game not over) by the
    table; searches without the flag keep tanh(score difference / 20)."""
    import r7core as rc
    s = G.custom(hands=[C("I5"), C("I3")], pals=[C("B2"), C("R7", "O6")], deck=C("O1"), cur=0, scores=(7, 30))
    t = s.step(0)                                     # P0 passes: P1 scores, round over, game not over
    assert t.round_over and not t.game_over
    a, b = t.scores

    def pass_value(**kw):
        srch = rc.FSearcher(sims=8, k=1, noise=False, seed=0, **kw)
        obs, lg = srch.begin(s)
        while True:
            nxt = srch.answer(np.full(len(lg), 1.0 / len(lg), np.float32), 0.0)
            if nxt is None: break
            obs, lg = nxt
        idx, _, _ = srch.result()
        return dict(zip([int(x) for x in idx], srch.values()))[0]
    try:
        tab = [0.0] * 1600; tab[a * 40 + b] = -0.75
        rc.set_round_table(tab)
        assert abs(pass_value(table=True) - (-0.75)) < 1e-6
        assert abs(pass_value() - np.tanh((a - b) / 20)) < 1e-6       # flag off: unchanged
    finally:
        rc.set_round_table(None)
    assert abs(pass_value(table=True) - np.tanh((a - b) / 20)) < 1e-6  # no table set: unchanged


def test_give_up_after_a_three_but_not_after_a_one_or_seven():
    """Confirmed in play: after playing a 3 the player may finish the turn while losing (= give up the round),
    even when a discard could save him; after a 1 or 7 action he must stay in (L-058)."""
    # P0 losing under Red (R7 vs R2); plays Y3 (draws O1), still losing; discarding... any canvas discard that wins is
    # optional now: END must be legal.
    s = G.custom(hands=[C("Y3", "G7"), C("I3", "B2")], pals=[C("R2"), C("R7")], deck=C("O1", "Y1", "G1"), cur=0)
    t = s.step(pal("Y3"))
    assert t.phase == CANVAS and END in set(t.legal())
    u = t.step(END)
    assert u.round_over and u.scores[1] > 0                     # gave up: the opponent scores
    # with the rule off, END while losing is offered only when no discard could save the turn
    s2 = G.new_game(1, give_up_mid_turn=False)
    assert s2 is not None
    # after a 1 action the player may not give up (stay rule): P0 plays Y1, takes a card, must then win
    s3 = G.custom(hands=[C("Y1", "G7"), C("I3", "B2")], pals=[C("R2"), C("R7", "B6")], deck=C("O1", "Y2"), cur=0)
    t3 = s3.step(pal("Y1"))
    assert t3.phase == A1
    for a in t3.legal():
        w = t3.step(a)
        if w.phase == CANVAS and not w.winning(0):
            assert END not in set(w.legal()) or len(w.legal()) == 1


def test_give_up_prior_is_neutral_in_the_search():
    """Nets trained before L-062 put a big prior on 'finish' in the canvas step (it used to be the normal finish). The
    search must judge giving up by its value: with a network that puts 99.9% on END, a clearly better discard still
    gets most of the visits."""
    import r7core as rc
    # P0 losing under Red after playing Y3 (draws O1); discarding G7... any winning discard keeps the round going.
    s = G.custom(hands=[C("Y3", "G7"), C("I3", "B2")], pals=[C("R2"), C("R7")], deck=C("O1", "Y1", "G1"), cur=0,
                 scores=(0, 30))
    t = s.step(pal("Y3"))
    assert t.phase == CANVAS and END in set(t.legal()) and not t.winning(0)
    srch = rc.FSearcher(sims=200, k=1, noise=False, seed=0)
    obs, lg = srch.begin(t)
    while True:
        p = np.full(len(lg), 1e-3, np.float32)
        if END in list(lg): p[list(lg).index(END)] = 0.999
        nxt = srch.answer(p / p.sum(), 0.0)              # every non-terminal leaf: value 0 for the mover
        if nxt is None: break
        obs, lg = nxt
    idx, pol, _ = srch.result()
    share = dict(zip([int(x) for x in idx], pol))
    assert share[END] < 0.5                              # giving up (opponent +7, near the end) is judged by value
