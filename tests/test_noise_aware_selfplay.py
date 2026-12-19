"""Noise-aware Gumbel root in self-play (exp 060): r7core.FSelfPlay(z_lambda, z_tau) and scripts/train.py
--z-lambda / --z-tau. Off = the plain Gumbel self-play, bit for bit; on = valid policy targets that differ; the
train.py workers really use the option (their self-play data differ from a plain --gumbel run with the same seed)."""
import os, subprocess, sys
import numpy as np
import pytest

r7core = pytest.importorskip("r7core")
RED7 = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def fake(obs, legal):
    lg = np.array([((int(a) * 2654435761) % 1009) / 150.0 for a in legal])
    e = np.exp(lg - lg.max())
    return (e / e.sum()).astype(np.float32), float(np.tanh(np.asarray(obs)[:50].sum() % 1.7 - 0.85))


def play(**kw):
    sp = r7core.FSelfPlay([3, 4, 5], sims=24, k=2, batch=3, **kw)
    while True:
        r = sp.requests()
        if r is None: break
        obs, legal, off = r
        out = [fake(obs[i], legal[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
        sp.submit(np.concatenate([p for p, _ in out]).astype(np.float32), np.asarray([v for _, v in out], np.float32))
    return sp.results()


def same_games(a, b):
    if len(a) != len(b): return False
    for x, y in zip(a, b):
        if set(x) != set(y): return False
        for k in x:
            u, v = x[k], y[k]
            if hasattr(u, "__len__") and not isinstance(u, str):
                if not np.array_equal(np.asarray(u), np.asarray(v)): return False
            elif u != v: return False
    return True


def test_off_is_plain_gumbel_selfplay():
    assert same_games(play(gumbel=True), play(gumbel=True, z_lambda=0.0, z_tau=0.0))


def test_on_gives_valid_and_different_targets():
    plain, nz = play(gumbel=True), play(gumbel=True, z_lambda=2.0, z_tau=0.03)
    assert all(g["leaks"] == 0 for g in nz)
    diff = 0
    for g in nz:
        pol, off = np.asarray(g["policy"]), np.asarray(g["legal_off"])
        assert not np.isnan(pol).any() and (pol >= 0).all()
        for i in range(len(off) - 1):
            assert abs(pol[off[i]:off[i + 1]].sum() - 1) < 1e-4
    for a, b in zip(plain, nz):        # the games diverge once a move differs; compare the targets of the first move
        diff += not np.array_equal(np.asarray(a["policy"])[:a["legal_off"][1]], np.asarray(b["policy"])[:b["legal_off"][1]])
    assert diff >= 1


def _train(out, extra):
    cmd = [sys.executable, "scripts/train.py", "--out", out, "--engine", "full", "--iters", "1", "--games-per-iter", "4",
           "--grad-steps", "2", "--batch", "8", "--sims", "16", "--K", "2", "--eval-games", "2", "--eval-opponents",
           "random", "--procs", "2", "--sp-batch", "4", "--hidden", "32", "--blocks", "1", "--seed", "5", "--gumbel"] + extra
    return subprocess.run(cmd, cwd=RED7, capture_output=True, text=True, timeout=600)


def test_train_uses_the_option_in_the_workers(tmp_path):
    from training.compact_buffer import CompactReplay
    a, b = str(tmp_path / "plain"), str(tmp_path / "nz")
    r = _train(a, [])
    assert r.returncode == 0, r.stderr[-2000:]
    r = _train(b, ["--z-lambda", "2", "--z-tau", "0.03"])
    assert r.returncode == 0, r.stderr[-2000:]
    assert "z_lambda 2.0 z_tau 0.03" in r.stdout and os.path.exists(os.path.join(b, "ckpt_iter001.pt"))
    import json
    cfg = json.load(open(os.path.join(b, "config.json")))
    assert cfg["z_lambda"] == 2.0 and cfg["z_tau"] == 0.03
    ia, ib = (CompactReplay.load(os.path.join(d, "buffer.pkl")).items for d in (a, b))
    differ = len(ia) != len(ib) or any(not np.array_equal(x[2], y[2]) for x, y in zip(ia, ib))   # stored policy values
    assert differ                       # same seeds, same net: only the workers' search option differs


def test_z_lambda_needs_gumbel(tmp_path):
    cmd = [sys.executable, "scripts/train.py", "--out", str(tmp_path / "x"), "--engine", "full", "--iters", "1", "--z-lambda", "2"]
    r = subprocess.run(cmd, cwd=RED7, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "--z-lambda / --z-tau need --gumbel" in r.stderr
