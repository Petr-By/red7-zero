"""scripts/grow_net.py (exp 067 arm G): a Red7Net grown in width and depth computes the same function, in eval mode,
through FastNet, and in train mode; the copies are not stuck together; net_from_state infers the new size."""
import os, sys
import numpy as np
import pytest
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import grow_net
from neural.network import Red7Net, net_from_state
from neural.fast_net import FastNet

N_IN, N_ACT = 458, 296


def small_net(hidden=32, blocks=2, seed=0):
    """A random net with non-trivial BN running statistics (a few training-mode batches with shifted inputs)."""
    torch.manual_seed(seed)
    net = Red7Net(obs_size=N_IN, action_size=N_ACT, hidden=hidden, num_blocks=blocks)
    net.train()
    with torch.no_grad():
        for i in range(5): net(torch.randn(256, N_IN) * (1 + i) + 0.3 * i)
        for p in net.parameters(): p.add_(0.1 * torch.randn_like(p))   # BN weights / biases away from 1 / 0
    return net.eval()


def x_batch(n=1024, seed=1):
    return grow_net.test_inputs(N_IN, n, seed)


@pytest.mark.parametrize("h,b", [(48, 2), (32, 4), (64, 5)])
def test_same_function_eval(h, b):
    net = small_net()
    g = grow_net.grow(net, h, b, seed=3)
    assert g.input_block[0].out_features == h and len(g.res_blocks) == b
    dp, dv = grow_net.max_diffs(net, g, x_batch())
    assert dp < 1e-4 and dv < 1e-4


def test_same_function_fastnet():
    net = small_net(); g = grow_net.grow(net, 64, 5, seed=4)
    X = x_batch(512).numpy()
    pa, va = FastNet(net).trunk(X); pb, vb = FastNet(g).trunk(X)
    fa, fb = FastNet(net), FastNet(g)
    idx = np.arange(N_ACT)
    la = np.stack([fa.logits(pa, i, idx) for i in range(len(X))]); lb = np.stack([fb.logits(pb, i, idx) for i in range(len(X))])
    assert np.abs(la - lb).max() < 1e-4 and np.abs(va - vb).max() < 1e-4


def test_same_function_train_mode():
    net = small_net(); g = grow_net.grow(net, 64, 5, seed=5)
    net.train(); g.train()
    x = x_batch(512, seed=7)
    dp, dv = grow_net.max_diffs(net, g, x)    # batch statistics of a copy = those of its source; new blocks = identity
    assert dp < 1e-3 and dv < 1e-3


def test_symmetry_is_broken():
    """A copied stream unit j and its source u have identical producer rows (input block Linear) at the start. Their
    gradients differ because every consumer splits u's outgoing weights between u and j with different fractions
    (f_j != f_u), so dL/dh_j != dL/dh_u; after one SGD step the two rows differ. (fc1 COLUMNS of j and u already
    differ before the step by the split, and their gradients are equal since h_j = h_u, so they are no test.)"""
    net = small_net(); g = grow_net.grow(net, 48, 2, seed=6)
    W = g.input_block[0].weight
    old = net.input_block[0].out_features
    src = {j: int(torch.nonzero((W[:old] == W[j]).all(1))[0]) for j in range(old, 48)}
    j, u = next(iter(src.items()))
    assert torch.equal(W[j], W[u])
    g.train()
    opt = torch.optim.SGD(g.parameters(), lr=0.1)
    torch.manual_seed(0)
    x = x_batch(256, seed=9)
    p, v = g(x)
    loss = (p * torch.randn_like(p)).sum() + (v * torch.randn_like(v)).sum()
    opt.zero_grad(); loss.backward(); opt.step()
    W = g.input_block[0].weight
    diff = [(W[j] - W[u]).abs().max().item() for j, u in src.items()]
    assert min(diff) > 1e-6


def test_saved_file_loads(tmp_path):
    net = small_net()
    ck = tmp_path / "in.pt"
    torch.save({"model_state": net.state_dict(), "iter": 3}, ck)
    out = tmp_path / "out.pt"
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "scripts", "grow_net.py"), "--ckpt", str(ck),
                        "--hidden", "48", "--blocks", "3", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    d = torch.load(out, map_location="cpu", weights_only=False)
    assert d["hidden"] == 48 and d["blocks"] == 3 and d["grown_from"] == str(ck)
    g = net_from_state(d["model_state"])
    assert g.input_block[0].out_features == 48 and len(g.res_blocks) == 3
