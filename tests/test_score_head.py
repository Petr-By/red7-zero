"""Exp 051: score head (score difference after the round / 20, linear) next to the value, used by the search as
value + beta * clip(score, +-1.5)."""
import math
import numpy as np
import pytest
import torch

r7core = pytest.importorskip("r7core")
from neural.network import Red7Net, net_from_state
from neural.fast_net import FastNet
from training.compact_buffer import CompactReplay, compact
from training.rust_selfplay import to_examples
from training.trainer import Trainer


def _flat_answer(sp):
    while True:
        r = sp.requests()
        if r is None: break
        _, _, off = r
        c = np.diff(off)
        sp.submit(np.concatenate([np.full(n, 1 / n, np.float32) for n in c]), np.zeros(len(c), np.float32))


def test_selfplay_score_targets_match_the_round_result():
    sp = r7core.FSelfPlay([3, 4], sims=16, k=2, value_mode="round", score_beta=1.0)
    _flat_answer(sp)
    for g in sp.results():
        sc, v = np.asarray(g["score"]), np.asarray(g["value"])
        assert len(sc) == len(v) > 0
        assert np.allclose(sc * 20, np.round(sc * 20))                     # whole points
        # value_mode round: value = tanh(diff / 20) unless the round ended the game (+-1)
        ok = np.abs(v) < 0.999
        assert np.allclose(v[ok], np.tanh(sc[ok]), atol=1e-5)
        assert np.all(np.sign(v) == np.sign(sc))


def _pass_q(g, beta):
    s = r7core.FSearcher(sims=64, k=2, noise=False, seed=1, score_beta=beta)
    obs, lg = s.begin(g)
    while True:
        n = len(lg)
        nxt = s.answer(np.full(n, 1.0 / n, np.float32), 0.0)
        if nxt is None: break
        obs, lg = nxt
    idx, _, _ = s.result()
    return float(np.asarray(s.values())[list(idx).index(0)])


def test_search_terminal_value_has_the_score_term():
    for seed in range(20):
        g = r7core.FGame.new_game(seed)
        if 0 in list(g.legal()):
            break
    else:
        pytest.skip("no position with a legal pass")
    me = g.cur
    after = g.step(0)
    assert after.round_over
    a, b = after.scores[me], after.scores[1 - me]
    q0, q1 = _pass_q(g, 0.0), _pass_q(g, 1.0)
    assert q0 == pytest.approx(math.tanh((a - b) / 20), abs=1e-5)
    assert q1 - q0 == pytest.approx(max(-1.5, min(1.5, (a - b) / 20)), abs=1e-5)


def test_fastnet_score_matches_torch_and_reloads():
    torch.manual_seed(0)
    net = Red7Net(obs_size=458, action_size=296, hidden=32, num_blocks=2, score=True)
    torch.nn.init.normal_(net.score_head[2].weight, std=0.3)
    net.eval()
    x = torch.randn(5, 458)
    with torch.no_grad():
        _, v, s = net.forward3(x)
    f = FastNet(net)
    _, fv, fs = f.trunk3(x.numpy())
    assert np.allclose(fv, v[:, 0].numpy(), atol=1e-5) and np.allclose(fs, s[:, 0].numpy(), atol=1e-5)
    again = net_from_state(net.state_dict())
    assert again.score_head is not None
    assert net_from_state(Red7Net(obs_size=458, action_size=296, hidden=32, num_blocks=2).state_dict()).score_head is None


def test_new_score_head_starts_at_zero():
    net = Red7Net(obs_size=458, action_size=296, hidden=32, num_blocks=2, score=True).eval()
    with torch.no_grad():
        _, _, s = net.forward3(torch.randn(3, 458))
    assert torch.all(s == 0)


def test_trainer_learns_the_score(tmp_path):
    sp = r7core.FSelfPlay([7, 8], sims=16, k=2, score_beta=1.0)
    _flat_answer(sp)
    ex = [e for g in sp.results() for e in to_examples(g, 296)]
    assert len(ex[0]) == 5
    buf = CompactReplay(10_000, 458, 296)
    buf.add([e for e in ex])
    assert len(buf.sample(4)) == 4 and len(buf.sample(4, scores=True)) == 5
    assert len(compact(ex[0][:4])) == 5                                   # old examples still work
    torch.manual_seed(0)
    net = Red7Net(obs_size=458, action_size=296, hidden=32, num_blocks=2, score=True)
    tr = Trainer(net, torch.optim.Adam(net.parameters(), lr=3e-3), None, buf, batch_size=64,
                 log_dir=str(tmp_path), checkpoint_dir=str(tmp_path))
    first = tr.train_step()["score_loss"]
    for _ in range(60): last = tr.train_step()["score_loss"]
    assert last < first
