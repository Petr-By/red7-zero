#!/usr/bin/env python3
"""Grow a trained Red7Net to a wider residual stream / more blocks while computing the same function (exp 067 arm G).

  python scripts/grow_net.py --ckpt <in.pt> --hidden H --blocks B --out <out.pt> [--seed 0]

Function-preserving (Net2Net-style, Chen et al. 2016):
- Width (stream and inside every block): each new unit copies a source unit. Every PRODUCER of the unit (input block
  Linear + BN, a block's fc1 + bn1 for inner units, fc2 + bn2 for stream units) gets the source's row and BN
  parameters / running statistics, so the copy equals its source in eval and in train mode, after every block
  (the residual add keeps copies equal because both terms are copies). Every CONSUMER (fc1 / fc2 columns, the
  first layer of the policy and value heads) splits the source's column between the source and its copies with
  random positive fractions that sum to 1: exact, and the copies get different gradients (symmetry broken).
- Depth: new blocks are appended after the old ones with bn2.weight = bn2.bias = 0, so a new block returns
  relu(0 + x) = x (x >= 0 after a ReLU), exact in eval and train mode. Their other weights: PyTorch defaults.
The input size, the heads' inner sizes (128, 64) and the output sizes are kept. The output has "model_state" (read by
train.py --init and neural.network.net_from_state), "grown_from", "hidden", "blocks". Exits 1 if the grown net
differs from the original by more than 1e-3 (policy logits or value) on 2,048 random inputs.
"""
from __future__ import annotations
import argparse, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import numpy as np
import torch

from neural.network import Red7Net, net_from_state


def _sources(old, new, rng):
    """src[j] for j < new: identity for the old units, new units spread as evenly as possible over random sources."""
    extra = new - old
    src = list(range(old))
    reps = (extra + old - 1) // old if extra > 0 else 0
    pool = []
    for _ in range(reps): pool += list(rng.permutation(old))
    return np.asarray(src + pool[:extra], dtype=np.int64)


def _fractions(src, rng):
    """Per unit j a positive fraction f[j]; within each source group the fractions sum to 1. A pair: u ~ U(0.3, 0.7)
    and 1 - u; larger groups: U(0.3, 0.7) draws normalised."""
    f = np.ones(len(src))
    for u in np.unique(src):
        g = np.flatnonzero(src == u)
        if len(g) == 1: continue
        if len(g) == 2:
            x = rng.uniform(0.3, 0.7); f[g] = [x, 1 - x]
        else:
            x = rng.uniform(0.3, 0.7, len(g)); f[g] = x / x.sum()
    return f


def _copy_bn(dst, src_bn, idx):
    for n in ("weight", "bias", "running_mean", "running_var"):
        getattr(dst, n).data.copy_(getattr(src_bn, n).data[idx])
    dst.num_batches_tracked.data.copy_(src_bn.num_batches_tracked.data)


def grow(net: Red7Net, hidden: int, blocks: int, seed: int = 0) -> Red7Net:
    old_h = net.input_block[0].out_features; old_b = len(net.res_blocks)
    assert hidden >= old_h and blocks >= old_b, "only growing is supported"
    assert net.score_head is None, "nets with a score head are not supported"
    rng = np.random.default_rng(seed)
    n_in = net.input_block[0].in_features; n_act = net.policy_head[2].out_features
    torch.manual_seed(seed)
    new = Red7Net(obs_size=n_in, action_size=n_act, hidden=hidden, num_blocks=blocks, score=False)
    s = torch.as_tensor(_sources(old_h, hidden, rng))                     # the stream map, the same everywhere
    with torch.no_grad():
        # input block: producer of the stream
        new.input_block[0].weight.copy_(net.input_block[0].weight[s]); new.input_block[0].bias.copy_(net.input_block[0].bias[s])
        _copy_bn(new.input_block[1], net.input_block[1], s)
        for b in range(old_b):
            o, n = net.res_blocks[b], new.res_blocks[b]
            t = torch.as_tensor(_sources(old_h, hidden, rng))             # inner map of this block
            fs = torch.as_tensor(_fractions(s.numpy(), rng), dtype=o.fc1.weight.dtype)   # fc1 consumes the stream
            ft = torch.as_tensor(_fractions(t.numpy(), rng), dtype=o.fc2.weight.dtype)   # fc2 consumes the inner units
            n.fc1.weight.copy_(o.fc1.weight[t][:, s] * fs[None, :]); n.fc1.bias.copy_(o.fc1.bias[t])
            _copy_bn(n.bn1, o.bn1, t)
            n.fc2.weight.copy_(o.fc2.weight[s][:, t] * ft[None, :]); n.fc2.bias.copy_(o.fc2.bias[s])
            _copy_bn(n.bn2, o.bn2, s)                                     # fc2 + bn2 produce the stream
        for b in range(old_b, blocks):                                    # new blocks: identity
            new.res_blocks[b].bn2.weight.zero_(); new.res_blocks[b].bn2.bias.zero_()
        for hn, ho in ((new.policy_head, net.policy_head), (new.value_head, net.value_head)):
            f = torch.as_tensor(_fractions(s.numpy(), rng), dtype=ho[0].weight.dtype)
            hn[0].weight.copy_(ho[0].weight[:, s] * f[None, :]); hn[0].bias.copy_(ho[0].bias)
            hn[2].weight.copy_(ho[2].weight); hn[2].bias.copy_(ho[2].bias)
    return new.eval()


def test_inputs(n_in, n=2048, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = (torch.rand(n // 2, n_in, generator=g) < 0.1).float()
    b = torch.randn(n - n // 2, n_in, generator=g)
    return torch.cat([a, b])


def max_diffs(a: Red7Net, b: Red7Net, x):
    with torch.no_grad():
        pa, va = a(x); pb, vb = b(x)
    return float((pa - pb).abs().max()), float((va - vb).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--blocks", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    net = net_from_state(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model_state"]).eval()
    g = grow(net, a.hidden, a.blocks, a.seed)
    dp, dv = max_diffs(net, g, test_inputs(net.input_block[0].in_features, seed=a.seed))
    print(f"{a.ckpt}: {net.input_block[0].out_features}x{len(net.res_blocks)} -> {a.hidden}x{a.blocks}; "
          f"max |policy logit diff| {dp:.3e}, max |value diff| {dv:.3e}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"model_state": g.state_dict(), "grown_from": a.ckpt, "hidden": a.hidden, "blocks": a.blocks}, a.out)
    if dp > 1e-3 or dv > 1e-3:
        print("ERROR: the grown net does not compute the same function"); sys.exit(1)


if __name__ == "__main__":
    main()
