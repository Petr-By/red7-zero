"""Tests for honest self-play, the compact buffer and the resumable scripts/train.py."""
import json
import os
import subprocess
import sys

import numpy as np
import torch

from neural.network import Red7Net
from neural.encoder import ACTION_DIM
from training.self_play import SelfPlayWorker
from training.compact_buffer import CompactReplay, compact, forfeit_mass

RED7 = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _game(K, seed=3):
    torch.manual_seed(0)
    net = Red7Net().eval()
    return SelfPlayWorker(net, num_simulations=6, num_determinizations=K).generate_game(seed=seed)


def test_honest_selfplay_examples_are_valid_and_reproducible():
    ex = _game(K=2)
    assert len(ex) > 5
    for state, policy, value, mask in ex:
        assert state.shape == (208,) and policy.shape == (ACTION_DIM,) and mask.shape == (ACTION_DIM,)
        assert abs(policy.sum() - 1) < 1e-4 and not (policy[~mask] > 0).any()   # policy only on legal moves
        assert value in (-1.0, 0.0, 1.0)
    ex2 = _game(K=2)
    assert len(ex) == len(ex2) and all(np.array_equal(a[1], b[1]) for a, b in zip(ex, ex2))


def test_value_modes():
    torch.manual_seed(0)
    net = Red7Net().eval()
    vals = {}
    for mode in ("game", "round", "mix"):
        ex = SelfPlayWorker(net, num_simulations=4, num_determinizations=2, value_mode=mode).generate_game(seed=5)
        vals[mode] = np.array([e[2] for e in ex])
        assert (np.abs(vals[mode]) <= 1).all()
    assert set(np.unique(vals["game"])) <= {-1.0, 0.0, 1.0}                 # unchanged original behaviour
    assert len(np.unique(vals["round"])) > 3                                # graded, differs per round
    assert np.allclose(vals["mix"], 0.5 * vals["round"] + 0.5 * vals["game"], atol=1e-6)


def test_compact_buffer_roundtrip(tmp_path):
    ex = _game(K=0)
    buf = CompactReplay(max_size=10_000)
    buf.add(ex)
    assert len(buf) == len(ex)
    s, p, v, m = buf.sample(len(ex))
    assert s.shape == (len(ex), 208) and p.shape == (len(ex), ACTION_DIM) and m.dtype == bool
    assert np.allclose(p.sum(axis=1), 1, atol=1e-4) and not (p[~m] > 0).any()
    path = str(tmp_path / "b.pkl"); buf.dump(path)
    assert len(CompactReplay.load(path)) == len(buf)
    small = CompactReplay(max_size=3); small.add(ex)
    assert len(small) == 3                                   # ring buffer caps at max_size
    assert 0.0 <= forfeit_mass([compact(e) for e in ex]) <= 1.0


def test_train_script_runs_and_resumes(tmp_path):
    out = str(tmp_path / "run")
    base = [sys.executable, "scripts/train.py", "--out", out, "--games-per-iter", "1", "--grad-steps", "2", "--batch", "8",
            "--sims", "4", "--K", "2", "--eval-games", "2", "--procs", "1", "--save-every", "1"]
    r = subprocess.run(base + ["--iters", "1"], cwd=RED7, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run(base + ["--iters", "2"], cwd=RED7, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "resuming at iteration 1" in r.stdout
    recs = [json.loads(l) for l in open(os.path.join(out, "metrics.jsonl"))]
    assert [x["iter"] for x in recs] == [0, 1, 2]
    assert set(recs[0]["eval"]) == {"random", "greedy"} and recs[2]["total_games"] == 2
    assert os.path.exists(os.path.join(out, "ckpt_iter002.pt")) and os.path.exists(os.path.join(out, "ckpt_iter000.pt"))


def test_train_script_stop_file(tmp_path):
    out = tmp_path / "run"; out.mkdir()
    (out / "STOP").write_text("")
    cmd = [sys.executable, "scripts/train.py", "--out", str(out), "--iters", "3", "--games-per-iter", "1", "--grad-steps", "2",
           "--batch", "8", "--sims", "4", "--K", "2", "--eval-games", "2", "--procs", "1"]
    r = subprocess.run(cmd, cwd=RED7, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "stop file found after iteration 1" in r.stdout
    assert [json.loads(l)["iter"] for l in open(out / "metrics.jsonl")] == [0, 1]


def test_train_script_net_size_and_lr_schedule(tmp_path):
    out = str(tmp_path / "run")
    cmd = [sys.executable, "scripts/train.py", "--out", out, "--iters", "2", "--games-per-iter", "1", "--grad-steps", "2", "--batch", "8",
           "--sims", "4", "--K", "2", "--eval-games", "2", "--procs", "1", "--hidden", "32", "--blocks", "2", "--lr-final", "0.0001"]
    r = subprocess.run(cmd, cwd=RED7, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    from neural.network import net_from_state
    net = net_from_state(torch.load(os.path.join(out, "ckpt_iter002.pt"), map_location="cpu")["model_state"])
    assert net.input_block[0].out_features == 32 and len(net.res_blocks) == 2
