"""Fast inference for Red7Net, used by the search (never for training).

Why: a search needs ~200 network evaluations per move, one position at a time. PyTorch's per-call overhead
(module dispatch, autograd bookkeeping, batch-norm in eval mode, a 2500-wide policy layer of which ~17 outputs are
legal) dominated the cost: ~0.55 ms per position, versus ~0.03 ms of real arithmetic.

FastNet re-implements the eval-mode forward pass in plain numpy:
  * BatchNorm is folded into the preceding Linear (exact in eval mode),
  * the last policy layer is evaluated only for the legal actions (a row gather instead of 128x2500 multiply-adds),
  * positions can be evaluated in one batch (eval_batch), which is what lockstep self-play uses.
Outputs match Red7Net in eval mode to ~1e-6 (tests/test_fast_net.py).

Both evaluators share one interface:  eval_batch(states, legal_idx) -> [(priors over the legal actions, value)]
where legal_idx[i] is an int array of action indices of states[i] and the perspective is states[i].current_player.
"""
from __future__ import annotations
from typing import List, Sequence, Tuple

import numpy as np
import torch

from neural.encoder import encode_state, OBS_DIM


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class TorchEvaluator:
    """Reference evaluator: the original torch forward pass (batch of positions), legal softmax."""

    def __init__(self, network, device: str = "cpu"):
        self.network, self.device = network, device

    def eval_batch(self, states: Sequence, legal_idx: Sequence[np.ndarray]) -> List[Tuple[np.ndarray, float]]:
        x = torch.tensor(np.stack([encode_state(s, s.current_player) for s in states]), dtype=torch.float32, device=self.device)
        self.network.eval()
        with torch.no_grad():
            logits, value = self.network(x)
        logits = logits.cpu().numpy()
        value = value.squeeze(-1).cpu().numpy()
        return [(_softmax(logits[i][idx].astype(np.float64)), float(value[i])) for i, idx in enumerate(legal_idx)]


class FastNet:
    """numpy eval-mode copy of a Red7Net. Call refresh(net) after the weights change."""

    def __init__(self, network):
        self.refresh(network)

    def refresh(self, network) -> "FastNet":
        f32 = lambda t: np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)

        def fold(lin, bn):
            sc = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            return f32((lin.weight * sc[:, None]).T), f32((lin.bias - bn.running_mean) * sc + bn.bias)

        self.W0, self.b0 = fold(network.input_block[0], network.input_block[1])
        self.blocks = []
        for blk in network.res_blocks:
            self.blocks.append(fold(blk.fc1, blk.bn1) + fold(blk.fc2, blk.bn2))
        ph, vh = network.policy_head, network.value_head
        self.P1, self.pb1 = f32(ph[0].weight.T), f32(ph[0].bias)
        self.P2T, self.pb2 = f32(ph[2].weight), f32(ph[2].bias)            # (2500, 128): row gather per legal action
        self.V1, self.vb1 = f32(vh[0].weight.T), f32(vh[0].bias)
        self.V2, self.vb2 = f32(vh[2].weight.T), f32(vh[2].bias)
        sh = getattr(network, "score_head", None)                        # exp 051 score head (optional)
        self.has_score = sh is not None
        if sh is not None:
            self.S1, self.sb1 = f32(sh[0].weight.T), f32(sh[0].bias)
            self.S2, self.sb2 = f32(sh[2].weight.T), f32(sh[2].bias)
        return self

    def _body(self, X: np.ndarray) -> np.ndarray:
        X = X[:, :self.W0.shape[0]]          # a net trained on fewer inputs reads the first ones (311 / 409 / 458)
        h = np.maximum(X @ self.W0 + self.b0, 0.0)
        for A, a, B, b in self.blocks:
            o = np.maximum(h @ A + a, 0.0)
            h = np.maximum(o @ B + b + h, 0.0)
        return h

    def _heads(self, h: np.ndarray):
        p = np.maximum(h @ self.P1 + self.pb1, 0.0)
        v = np.tanh(np.maximum(h @ self.V1 + self.vb1, 0.0) @ self.V2 + self.vb2)[:, 0]
        return p, v

    def trunk(self, X: np.ndarray):
        return self._heads(self._body(X))

    def trunk3(self, X: np.ndarray):
        """(policy hidden, value, score) - score = predicted score difference / 20 (exp 051; needs a score head)."""
        h = self._body(X)
        p, v = self._heads(h)
        s = (np.maximum(h @ self.S1 + self.sb1, 0.0) @ self.S2 + self.sb2)[:, 0]
        return p, v, s

    def logits(self, p: np.ndarray, i: int, idx: np.ndarray) -> np.ndarray:
        return self.P2T[idx] @ p[i] + self.pb2[idx]

    def eval_batch(self, states: Sequence, legal_idx: Sequence[np.ndarray]) -> List[Tuple[np.ndarray, float]]:
        X = np.stack([encode_state(s, s.current_player) for s in states])
        p, v = self.trunk(X)
        return [(_softmax(self.logits(p, i, idx).astype(np.float64)), float(v[i])) for i, idx in enumerate(legal_idx)]
