"""Value-head diagnosis tools (exp 062, scripts/vdiag.py) and the self-play root value export (FSelfPlay "root_q",
"pov"). Tiny settings and small untrained networks."""
import argparse, glob, json, math, os, sys
import numpy as np
import pytest

r7core = pytest.importorskip("r7core")
torch = pytest.importorskip("torch")
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import vdiag


def fake(obs, legal):
    lg = np.array([((int(a) * 2654435761) % 1009) / 150.0 for a in legal])
    e = np.exp(lg - lg.max())
    return (e / e.sum()).astype(np.float32), float(np.tanh(np.asarray(obs)[:50].sum() % 1.7 - 0.85))


def play(seeds=(3, 4)):
    sp = r7core.FSelfPlay(list(seeds), sims=16, k=2, batch=2)
    while True:
        r = sp.requests()
        if r is None: break
        obs, legal, off = r
        out = [fake(obs[i], legal[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
        sp.submit(np.concatenate([p for p, _ in out]).astype(np.float32), np.asarray([v for _, v in out], np.float32))
    return sp.results()


def test_root_q_and_pov_exported():
    a, b = play(), play()
    for g, h in zip(a, b):
        rq, pov = np.asarray(g["root_q"]), np.asarray(g["pov"])
        assert rq.shape == pov.shape == np.asarray(g["value"]).shape
        assert np.isfinite(rq).all() and (np.abs(rq) <= 1.5).all() and set(pov.tolist()) <= {0, 1}
        for k in g:                                           # deterministic, every key
            assert np.array_equal(np.asarray(g[k]), np.asarray(h[k]))


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    from neural.network import Red7Net
    torch.manual_seed(0)
    net = Red7Net(obs_size=458, action_size=296, hidden=16, num_blocks=1).eval()
    p = str(tmp_path_factory.mktemp("ck") / "tiny.pt")
    torch.save({"model_state": net.state_dict(), "iter": 0}, p)
    return p


def test_gen_writes_shards_and_resumes(tmp_path, tiny_ckpt):
    out = str(tmp_path / "d")
    a = argparse.Namespace(ckpt=tiny_ckpt, games=3, sims=8, k=2, procs=1, seed=0, out=out)
    vdiag.gen(a)
    f = glob.glob(os.path.join(out, "shard_*.npz")); assert len(f) == 1
    m = os.path.getmtime(f[0]); vdiag.gen(a)
    assert os.path.getmtime(f[0]) == m                        # resumed: nothing redone
    D = vdiag.load_data(out)
    assert sorted(np.unique(D["gid"]).tolist()) == [0, 1, 2] and D["obs"].shape[1] == 458
    # the stored value is the self-play mix target: 0.75 tanh(score) + 0.25 result, or +-1 round value at game end
    plain = 0.75 * np.tanh(D["score"]) + 0.25 * D["result"]
    end = 0.75 * np.sign(D["score"]) + 0.25 * D["result"]
    assert np.all(np.isclose(D["value"], plain, atol=1e-5) | np.isclose(D["value"], end, atol=1e-5))
    assert np.isfinite(D["root_q"]).all()


def test_split_by_whole_games():
    gid = np.repeat(np.arange(200), 7)
    tr, ho = vdiag.split(gid)
    assert not set(gid[tr]) & set(gid[ho]) and set(gid[ho]) == {g for g in range(200) if g % 10 == 0}
    tr3, ho3 = vdiag.split(gid, 0.3, 1)
    assert set(gid[tr3]) <= set(gid[tr]) and len(set(gid[tr3])) == round(0.3 * 180) and np.array_equal(ho3, ho)


def test_mixq_target():
    assert np.allclose(vdiag.mixq_target([1.0, -0.5], [0.2, 0.4], 0.5), [0.6, -0.05])
    assert np.allclose(vdiag.mixq_target([1.0], [0.2], 0.0), [1.0])
    assert vdiag.mix_target((40, 30), 0, 0) == pytest.approx(1.0)
    assert vdiag.mix_target((10, 30), 0, 1) == pytest.approx(0.75 * math.tanh(-1.0) - 0.25)


def test_fit_learns_and_saves(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "syn"; d.mkdir()
    n = 3000
    obs = np.zeros((n, 458), np.float16); obs[:, 0] = rng.normal(0, 1, n)     # one informative input
    val = np.tanh(obs[:, 0].astype(np.float32))               # learnable
    np.savez(d / "shard_0000.npz", gid=np.arange(n, dtype=np.int32) // 10, obs=obs, pov=np.zeros(n, np.int8),
             value=val, result=np.sign(val), score=val, root_q=val, n_legal=np.full(n, 3, np.int16))
    out = str(tmp_path / "fit")
    vdiag.fit(argparse.Namespace(data=str(d), init="scratch", hidden=32, blocks=1, target="outcome", mix=0.5,
                                 epochs=4, lr=3e-3, frac=1.0, seed=0, batch=128, out=out))
    m = json.load(open(os.path.join(out, "metrics.json")))
    ep = m["epochs"]
    assert ep[-1]["train_loss"] < 0.5 * ep[0]["train_loss"] and ep[-1]["heldout_mse"] < 0.5 * ep[-1]["const_mse"]
    from neural.network import net_from_state
    net = net_from_state(torch.load(os.path.join(out, "final.pt"), map_location="cpu", weights_only=False)["model_state"])
    assert net.input_block[0].in_features == 458


def test_twin_stats_known_shares():
    rng = np.random.default_rng(0)
    N, T = 6000, 8
    mu = rng.normal(0, 0.3, N)
    Y = mu[:, None] + rng.normal(0, 0.5, (N, T))
    s = vdiag.twin_stats(Y, mu)
    assert s["predictable"] == pytest.approx(0.09, rel=0.08) and s["unpredictable"] == pytest.approx(0.25, rel=0.03)
    assert s["share"] == pytest.approx(1.0, abs=0.05) and s["corr"] > 0.8
    assert vdiag.twin_stats(Y, np.zeros(N))["share"] == pytest.approx(0.0, abs=0.08)
    assert vdiag.twin_stats(Y, 0.5 * mu)["share"] == pytest.approx(0.75, abs=0.06)


def test_twins_tiny(tmp_path, tiny_ckpt):
    out = str(tmp_path / "tw.npz")
    vdiag.twins(argparse.Namespace(ckpt=tiny_ckpt, positions=3, twins=2, sims=8, k=1, procs=1, seed=0, out=out))
    z = np.load(out)
    assert z["obs"].shape == (3, 458) and z["targets"].shape == (3, 2)
    assert (np.abs(z["targets"]) <= 1).all()
