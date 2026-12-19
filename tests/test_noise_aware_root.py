"""Noise-aware Gumbel root (exp 058, FSearcher z_lambda): the final move and the policy use score = logit + lambda * z,
z = a root move's mean per-deal value difference to the best covered move divided by its standard error across the
deals. Off (z_lambda 0, no Gumbel root, K = 1) = unchanged; the formula; the recorded +14 position (exact: the
deals agree); a statistical tie falls back to the prior (tested on the pure formula, r7core.noise_aware_root).
Shrinkage (exp 059, z_tau): every non-reference z times tau / sqrt(tau^2 + se^2); tau = 0 = the exp 058 root."""
import json, math, os, random
import numpy as np
import pytest

r7core = pytest.importorskip("r7core")
from tests._positions import cid, load, fgame

HERE = os.path.dirname(__file__)
EPS = 0.005


def fake(obs, legal):
    """Non-flat priors from the move ids; a value that depends on the observation (so values differ between moves)."""
    lg = np.array([((int(a) * 2654435761) % 1009) / 150.0 for a in legal])
    e = np.exp(lg - lg.max())
    return (e / e.sum()).astype(np.float32), float(np.tanh(np.asarray(obs)[:50].sum() % 1.7 - 0.85))


def positions(n=15):
    out, s = [], 0
    while len(out) < n:
        rng = random.Random(s); g = r7core.FGame.new_game(s); s += 1
        for _ in range(rng.randrange(0, 12)):
            if g.round_over: break
            g = g.step(rng.choice(list(g.legal())))
        if not g.round_over and len(g.legal()) >= 2: out.append(g)
    return out


def search(g, evalf=fake, **kw):
    s = r7core.FSearcher(**dict(dict(sims=300, k=4, c_puct=1.0, temp=1.0, noise=False, seed=0), **kw))
    obs, lg = s.begin(g)
    root = None
    while True:
        p, v = evalf(obs, lg)
        if root is None: root = np.asarray(p, dtype=np.float64)
        nxt = s.answer(p, v)
        if nxt is None: break
        obs, lg = nxt
    idx, pol, _ = s.result()
    return [int(a) for a in idx], np.asarray(pol, dtype=np.float64), s, root


def same(r1, r2):
    return r1[0] == r2[0] and np.array_equal(r1[1], r2[1]) and r1[2].chosen() == r2[2].chosen()


def test_off_is_unchanged():
    for i, g in enumerate(positions()):
        for k in (2, 4):
            plain = search(g, seed=i, k=k, gumbel=True)
            assert same(plain, search(g, seed=i, k=k, gumbel=True, z_lambda=0.0))
            assert all(math.isnan(x) for x in plain[2].root_z()[0])
        assert same(search(g, seed=i, k=4), search(g, seed=i, k=4, z_lambda=2.0))      # inert without the Gumbel root


def test_k1_is_plain_gumbel():
    for i, g in enumerate(positions()):
        a, b = search(g, seed=i, k=1, gumbel=True), search(g, seed=i, k=1, gumbel=True, z_lambda=2.0)
        assert same(a, b) and all(math.isnan(x) for x in b[2].root_z()[0])


def test_formula():
    n = 0
    for i, g in enumerate(positions()):
        if g.phase == 4 and not g.winning(g.cur):     # neutral_prior would change the root priors: skip
            continue
        idx, pol, s, pr = search(g, seed=i, k=4, gumbel=True, z_lambda=2.0)
        z, se = (np.asarray(x) for x in s.root_z())
        if np.isnan(z).all(): continue                 # fewer than two covered moves: plain Gumbel finish
        n += 1
        assert np.isfinite(z).all() and (z <= 0).all() and (se >= EPS - 1e-12).all()
        assert pol.sum() == pytest.approx(1.0, abs=1e-5)
        sc = np.log(np.maximum(pr, 1e-12)) + 2.0 * z
        e = np.exp(sc - sc.max())
        assert np.allclose(pol, e / e.sum(), atol=1e-5)
        q = np.asarray(s.values(), dtype=np.float64)   # covered moves have a value; the reference is one of them
        assert sum(1 for j in range(len(idx)) if z[j] == 0 and se[j] == EPS) == 1      # the reference
        assert not np.isnan(q[s.chosen()])
    assert n >= 10


def five_step():
    g, mis = fgame(r7core, load())
    assert mis == 0
    return g


def adversarial():
    """As tests/test_gumbel.py: the root prior puts 97% on green 4 (+12); every other request is flat."""
    st = dict(first=True)
    def ev(obs, lg):
        lg = list(lg)
        if st["first"]:
            p = np.full(len(lg), 0.01, np.float32); p[lg.index(cid("green", 4) + 198)] = 0.97
            st["first"] = False
            return p / p.sum(), 0.0
        return np.full(len(lg), 1.0 / len(lg), np.float32), 0.0
    return ev


@pytest.mark.parametrize("sims,k", [(1600, 4), (800, 2)])
def test_plus14_line_and_exact_se(sims, k):
    g = five_step()
    idx, pol, s, _ = search(g, adversarial(), sims=sims, k=k, gumbel=True, z_lambda=2.0)
    assert idx[s.chosen()] == cid("violet", 2) + 198
    z, se = s.root_z()
    q = s.values()
    covered = [j for j in range(len(idx)) if not math.isnan(z[j]) and not math.isnan(q[j])]
    assert len(covered) == len(idx)                      # 3 moves, all visited in every deal
    for j in covered:                                    # nothing hidden matters: the deals agree exactly
        assert se[j] == pytest.approx(EPS, abs=1e-12)


def test_statistical_tie_falls_back_to_the_prior():
    """Pure formula: every move has the same value in every deal -> z = 0 for all, the top-prior move is chosen."""
    logits = [math.log(p) for p in (0.1, 0.5, 0.3, 0.1)]
    qd = [[0.2, 0.2, 0.2, 0.2]] * 4
    score, z, se, ch = r7core.noise_aware_root(qd, logits, [0.0] * 4, 0.2, 2.0, 3.0, EPS, 0.0)
    assert ch == 1 and z == [0.0] * 4 and score == pytest.approx(logits)
    # same, but values differ between deals by the same amount for every move (deal noise shared by all moves)
    qd = [[0.1 * w] * 4 for w in range(4)]
    assert r7core.noise_aware_root(qd, logits, [0.0] * 4, 0.0, 2.0, 3.0, EPS, 0.0)[3] == 1
    # a clear, consistent difference overrides the prior; an unvisited move gets z <= 0 from v_mix
    qd = [[0.5, 0.2, 0.2, float("nan")]] * 4
    score, z, se, ch = r7core.noise_aware_root(qd, logits, [0.0] * 4, 0.3, 2.0, 3.0, EPS, 0.0)
    assert ch == 0 and z[0] == 0.0 and z[1] == pytest.approx(-0.3 / EPS)
    assert se[3] == pytest.approx(math.sqrt(EPS ** 2 + 0.15 ** 2)) and z[3] == pytest.approx(-0.2 / se[3])
    assert r7core.noise_aware_root([[0.1, 0.2]], logits[:2], [0.0] * 2, 0.0, 2.0, 3.0, EPS, 0.0) is None     # K = 1


# ------------------------------------------------------------------ shrinkage (exp 059)

def test_tau_0_is_the_plain_noise_aware_root():
    for i, g in enumerate(positions()):
        for k in (2, 4):
            a = search(g, seed=i, k=k, gumbel=True, z_lambda=2.0)
            for kw in (dict(z_tau=0.0), {}):
                b = search(g, seed=i, k=k, gumbel=True, z_lambda=2.0, **kw)
                assert same(a, b)
                za, zb = a[2].root_z(), b[2].root_z()
                assert np.array_equal(za[0], zb[0], equal_nan=True) and np.array_equal(za[1], zb[1], equal_nan=True)


def test_shrinkage_formula():
    rng = np.random.default_rng(0)
    for t in range(20):
        n, K = 6, 3
        qd = rng.normal(0, 0.2, (K, n)).tolist()
        qd[1][5] = float("nan")                          # one move not covered
        logits = rng.normal(0, 1, n).tolist()
        args = (qd, logits, [0.0] * n, float(rng.normal(0, 0.2)), 2.0, 3.0, EPS)
        s0, z0, se0, _ = r7core.noise_aware_root(*args, 0.0)
        tau = [0.03, 0.06, 0.2][t % 3]
        s1, z1, se1, ch = r7core.noise_aware_root(*args, tau)
        ref = [j for j in range(n) if z0[j] == 0 and se0[j] == EPS]
        assert len(ref) == 1 and z1[ref[0]] == 0.0
        assert se1 == se0
        for j in range(n):
            if j != ref[0]:
                assert z1[j] == pytest.approx(z0[j] * tau / math.sqrt(tau ** 2 + se0[j] ** 2), abs=1e-12)
        assert s1 == pytest.approx([l + 2.0 * z for l, z in zip(logits, z1)], abs=1e-12)


@pytest.mark.parametrize("sims,k", [(1600, 4), (800, 2)])
def test_plus14_line_with_shrinkage(sims, k):
    idx, pol, s, _ = search(five_step(), adversarial(), sims=sims, k=k, gumbel=True, z_lambda=2.0, z_tau=0.03)
    assert idx[s.chosen()] == cid("violet", 2) + 198
