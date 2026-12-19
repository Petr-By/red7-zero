"""exp 068 (measurement only): searches that cheat. FGame.determinize_peek (the opponent's cards in a mask are always
dealt to the opponent, nothing else known changes, pubh unchanged), FSearcher.set_peek(0) is bit-identical to an
honest search, and the azgzp / azgzx bot specs (per-game peek set; no leak warnings)."""
import random
import numpy as np
import pytest
import torch

r7core = pytest.importorskip("r7core")
from evaluation import full_play

ALL = (1 << 49) - 1


def positions(n=12, seed0=0):
    out, s = [], seed0
    while len(out) < n:
        rng = random.Random(s); g = r7core.FGame.new_game(s); s += 1
        for _ in range(rng.randrange(0, 14)):
            if g.round_over: break
            g = g.step(rng.choice(list(g.legal())))
        if not g.round_over and len(g.legal()) >= 2 and len(g.hand(1 - g.cur)) >= 3: out.append(g)
    return out


def bits(xs): return sum(1 << c for c in xs)


def test_determinize_peek():
    rng = np.random.default_rng(0)
    for g in positions(8):
        me, op = g.cur, 1 - g.cur
        true_opp = set(g.hand(op))
        pool_cards = set(range(49)) - set(g.hand(me)) - set(g.palette(0)) - set(g.palette(1)) - set(g.canvas_cards()) \
            - set(g.pile(0)) - set(g.pile(1))
        mask = bits(c for c in range(49) if rng.random() < 0.5)
        peeked = {c for c in true_opp if mask >> c & 1}
        seen_other = set()
        for seed in range(200):
            w = g.determinize_peek(seed, mask)
            w.check_cards()                                           # no card twice, none missing
            assert peeked <= set(w.hand(op)) and len(w.hand(op)) == len(true_opp)
            assert w.hand(me) == g.hand(me) and w.palette(0) == g.palette(0) and w.palette(1) == g.palette(1)
            assert w.canvas_cards() == g.canvas_cards() and w.pile(0) == g.pile(0) and w.pile(1) == g.pile(1)
            assert w.known_top() == g.known_top() and w.known_hand(op) == g.known_hand(op)
            assert w.deck_size == g.deck_size and w.cur == g.cur and w.phase == g.phase
            assert set(w.hand(op)) | set(w.known_top()) <= pool_cards | true_opp
            o1, o0 = np.asarray(w.obs(me)), np.asarray(g.obs(me))
            assert np.array_equal(o1[409:458], o0[409:458])         # pubh blocks: only what is really public
            seen_other |= set(w.hand(op)) - peeked
        if len(peeked) < len(true_opp):
            assert len(seen_other) > len(true_opp) - len(peeked)      # the non-peeked cards do vary
        # mask 0 = determinize exactly; mask all = the true opponent hand in every world
        for seed in range(20):
            assert g.determinize_peek(seed, 0).hand(op) == g.determinize(seed).hand(op)
            assert set(g.determinize_peek(seed, ALL).hand(op)) == true_opp


def fake(obs, legal):
    n = len(legal)
    return np.full(n, 1.0 / n, np.float32), 0.0


def run(g, peek=None, **kw):
    s = r7core.FSearcher(sims=64, k=4, c_puct=1.0, temp=0.0, noise=False, seed=5, **kw)
    if peek is not None: s.set_peek(peek)
    obs, lg = s.begin(g)
    while True:
        p, v = fake(obs, lg); nxt = s.answer(p, v)
        if nxt is None: break
        obs, lg = nxt
    idx, pol, leaks = s.result()
    return list(idx), np.asarray(pol), s.chosen(), leaks


@pytest.mark.parametrize("kw", [{}, dict(gumbel=True, z_lambda=3.0)])
def test_peek_0_is_bit_identical(kw):
    for g in positions(6, 100):
        a, b = run(g, **kw), run(g, 0, **kw)
        assert a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2] == b[2] and a[3] == b[3] == 0


def test_full_peek_and_no_redeal_have_no_leaks():
    for g in positions(6, 200):
        assert run(g, ALL, gumbel=True, z_lambda=3.0)[3] == 0
        assert run(g, None, gumbel=True, z_lambda=3.0, redeal=False)[3] == 0


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    from neural.network import Red7Net
    torch.manual_seed(0)
    p = str(tmp_path_factory.mktemp("ck") / "tiny.pt")
    torch.save({"model_state": Red7Net(obs_size=458, action_size=296, hidden=16, num_blocks=1).eval().state_dict(),
                "iter": 0}, p)
    return p


def test_specs_play_and_peek_set_per_game(tiny_ckpt):
    x = full_play.make_fbot(f"azgzx-search:{tiny_ckpt}:16:2:3", seed=1)
    p = full_play.make_fbot(f"azgzp-search:{tiny_ckpt}:16:2:3:0.3", seed=1)
    ref = full_play.make_fbot(f"az-search:{tiny_ckpt}:16:2", seed=2)
    w, sc, _ = full_play.play_fgame(x, ref, 11)                 # act() asserts leaks == 0 on every search
    assert max(sc) >= 40
    log = []
    orig = p.s.set_peek
    class Rec:                                                  # record the mask of every decision
        def __init__(s, inner): s.inner = inner
        def __getattr__(s, k): return getattr(s.inner, k)
        def set_peek(s, m): log.append((p._pk_game, m)); s.inner.set_peek(m)
    p.s = Rec(p.s)
    for gs in (21, 22):                                         # the same bot object plays two games (as in h2h)
        full_play.play_fgame(p, ref, gs)
    by_game = {}
    for gi, m in log: by_game.setdefault(gi, set()).add(m)
    assert sorted(by_game) == [0, 1] and all(len(v) == 1 for v in by_game.values())
    m0, m1 = by_game[0].pop(), by_game[1].pop()
    assert m0 != m1 and 0 < bin(m0).count("1") < 49
