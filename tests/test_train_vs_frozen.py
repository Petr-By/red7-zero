"""exp 075 stage 2 (scripts/train_vs_frozen.py): the Python self-play loop writes the same kind of targets as the Rust
self-play (support = legal moves, sums to 1, one-hot after the temperature moves, value = mix formula), the frozen
side plays exactly the azgz-search bot's moves, both arms run end to end and write checkpoints the az: specs load,
and iteration 0 is the initial net. Tiny random nets, few simulations."""
import json, os, subprocess, sys
import numpy as np
import pytest
import torch

r7core = pytest.importorskip("r7core")
HERE = os.path.dirname(__file__); RED7 = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(RED7, "scripts"))
import train_vs_frozen as T

CFG = dict(sims=24, k=2, temp_moves=30, fsims=24, fk=2, flam=3.0)


@pytest.fixture(scope="module")
def ck(tmp_path_factory):
    from neural.network import Red7Net
    torch.manual_seed(0)
    net = Red7Net(obs_size=458, action_size=296, hidden=16, num_blocks=1)
    net.train()
    with torch.no_grad():
        for _ in range(3): net(torch.rand(128, 458))
    p = str(tmp_path_factory.mktemp("ck") / "tiny.pt")
    torch.save({"model_state": net.eval().state_dict(), "iter": 0}, p)
    return p


def _check_targets(games):
    n1 = 0
    for g in games:
        for obs, pol, val, mask in g:
            assert obs.shape == (458,) and pol.shape == (296,) and mask.shape == (296,)
            assert abs(pol.sum() - 1) < 1e-5 and not (pol[~mask] > 0).any() and -1 <= val <= 1
            n1 += (pol > 0).sum() == 1
    return n1


@pytest.mark.parametrize("frozen", [False, True])
def test_targets(ck, frozen):
    sd = torch.load(ck, weights_only=False)["model_state"]
    games, st = T.play_games((sd, ck if frozen else "", [5, 6], dict(CFG)))
    assert st["games"] == 2 and st["stored"] == sum(len(g) for g in games)
    assert _check_targets(games) > 0                     # temperature-0 decisions are one-hot, as in the Rust loop
    if not frozen: assert st["stored"] == st["decisions"]  # self-play: both seats stored
    else: assert st["stored"] < st["decisions"]


def test_value_formula_matches_rust(ck):
    """The Rust self-play's value targets follow the formula this loop uses (rebuilt from its score / winner / pov)."""
    from training.rust_selfplay import eval_obs
    from neural.network import net_from_state
    from neural.fast_net import FastNet
    f = FastNet(net_from_state(torch.load(ck, weights_only=False)["model_state"]))
    sp = r7core.FSelfPlay([3, 4], sims=16, k=2, batch=2)
    while True:
        r = sp.requests()
        if r is None: break
        obs, legal, off = r
        pri, val = eval_obs(f, np.asarray(obs), np.asarray(legal, np.int64), np.asarray(off))
        sp.submit(pri, val)
    for g in sp.results():
        pov, sc, v = np.asarray(g["pov"]), np.asarray(g["score"]), np.asarray(g["value"])
        gv = np.where(pov == g["winner"], 1.0, -1.0)
        plain = 0.75 * np.tanh(sc) + 0.25 * gv; end = 0.75 * np.sign(sc) + 0.25 * gv
        assert np.all(np.isclose(v, plain, atol=1e-5) | np.isclose(v, end, atol=1e-5))
        pol, off = np.asarray(g["policy"]), np.asarray(g["legal_off"])
        assert all(abs(pol[off[i]:off[i + 1]].sum() - 1) < 1e-4 for i in range(len(off) - 1))
    assert T.value_target([[10, 30]], 0, 0, 1) == pytest.approx(0.75 * np.tanh(-1.0) - 0.25)
    assert T.value_target([[41, 30]], 0, 0, 0) == pytest.approx(1.0)


def test_frozen_moves_equal_bot(ck):
    from evaluation.full_play import make_fbot
    sd = torch.load(ck, weights_only=False)["model_state"]
    trace = []
    T.play_games((sd, ck, [7, 8], dict(CFG, trace=trace)))
    assert len(trace) > 20
    bots = {}
    for seed, g, a in trace:                              # one bot per game, its decisions in order
        b = bots.setdefault(seed, make_fbot(f"azgz-search:{ck}:{CFG['fsims']}:{CFG['fk']}:{CFG['flam']}", seed=2 * seed + 2))
        assert int(b.act(g)) == a


@pytest.mark.parametrize("arm", ["A", "B"])
def test_smoke_runs_and_checkpoints(ck, tmp_path, arm):
    out = tmp_path / arm
    cmd = [sys.executable, "scripts/train_vs_frozen.py", "--init", ck, "--frozen", ck if arm == "A" else "",
           "--out", str(out), "--iters", "2", "--games-per-iter", "2", "--grad-steps", "2", "--batch", "16",
           "--sims", "16", "--K", "2", "--procs", "1", "--save-every", "1"]
    r = subprocess.run(cmd, cwd=RED7, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    recs = [json.loads(l) for l in open(out / "metrics.jsonl")]
    assert [x["iter"] for x in recs] == [1, 2] and (recs[0]["learner_win_rate"] is None) == (arm == "B")
    from evaluation.full_play import make_fbot
    for name in ("ckpt_iter000.pt", "ckpt_iter002.pt", "final.pt"):
        make_fbot(f"az:{out / name}").act(r7core.FGame.new_game(1))
    from neural.network import net_from_state
    a = net_from_state(torch.load(out / "ckpt_iter000.pt", weights_only=False)["model_state"])
    b = net_from_state(torch.load(ck, weights_only=False)["model_state"])
    x = torch.rand(32, 458)
    with torch.no_grad(): assert torch.equal(a(x)[0], b(x)[0]) and torch.equal(a(x)[1], b(x)[1])
