"""Frozen full-rules AlphaZero net as the opponent of a PPO learner (exp 075, scripts/train_ppo.py --opponent azf:<ckpt>).

VecGames.collect() calls opponent(obs) on the PPO observation (r7core FGame.obs, 458 numbers) and plays the argmax of
the returned logits over the legal moves. This wrapper computes the policy exactly as the `az:<ckpt>` bot of
evaluation/full_play.py does (az_eval: numpy FastNet, the net reads the FIRST n_in numbers of the same observation -
311 / 409 / 458 depending on the net; logits = P2T @ p + pb2), so the opponent's move is that bot's move.
"""
from __future__ import annotations
import numpy as np
import torch


class AZOpponent:
    def __init__(self, path: str):
        from neural.network import net_from_state
        from neural.fast_net import FastNet
        self.f = FastNet(net_from_state(torch.load(path, map_location="cpu", weights_only=False)["model_state"]))
        self.n_in = self.f.W0.shape[0]

    def eval(self):
        return self

    def __call__(self, x):
        X = np.asarray(x.numpy() if isinstance(x, torch.Tensor) else x, dtype=np.float32)
        out = np.empty((len(X), self.f.P2T.shape[0]), np.float32); val = np.empty(len(X), np.float32)
        for r in range(len(X)):                                   # one row at a time, as the az: bot evaluates
            p, v = self.f.trunk(X[r:r + 1, :self.n_in])
            out[r] = self.f.P2T @ p[0] + self.f.pb2; val[r] = v[0]
        return torch.from_numpy(out), torch.from_numpy(val)
