"""Compact replay buffer: stores policies and masks sparsely (about 30 non-zeros out of 2500), so 100k positions
take ~150 MB instead of ~1.3 GB, can be pickled for resumable training, and sampling is O(batch) (the old
ReplayBuffer copies the whole deque on every sample). Same interface as ReplayBuffer for Trainer:
sample(batch) -> dense (states, policies, values, masks); len().
"""
from __future__ import annotations
import os
import pickle
import random
from typing import List, Tuple

import numpy as np

from neural.encoder import ACTION_DIM, OBS_DIM

Compact = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.float32]  # state, pol_idx, pol_val, mask_idx, value


def compact(example: Tuple) -> Compact:
    """(state_enc, policy[2500], value, mask[2500][, score]) -> sparse tuple (score appended if given; exp 051)."""
    state, policy, value, mask = example[:4]
    pidx = np.flatnonzero(policy)
    out = (np.asarray(state, dtype=np.float32), pidx.astype(np.int16), np.asarray(policy[pidx], dtype=np.float32),
           np.flatnonzero(mask).astype(np.int16), np.float32(value))
    return out + (np.float32(example[4]),) if len(example) > 4 else out


def forfeit_mass(items: List[Compact]) -> float:
    """Average search-policy probability on the forfeit action (index 0). A healthy search keeps this small."""
    if not items:
        return 0.0
    return float(np.mean([float(it[2][it[1] == 0].sum()) for it in items]))


class CompactReplay:
    def __init__(self, max_size: int = 100_000, obs_dim: int = OBS_DIM, act_dim: int = ACTION_DIM):
        self.max_size, self.obs_dim, self.act_dim = max_size, obs_dim, act_dim
        self.items: List[Compact] = []
        self.pos = 0

    def __len__(self) -> int:
        return len(self.items)

    def add_compact(self, items: List[Compact]) -> None:
        for it in items:
            if len(self.items) < self.max_size:
                self.items.append(it)
            else:
                self.items[self.pos] = it
                self.pos = (self.pos + 1) % self.max_size

    def add(self, examples: List[Tuple]) -> None:
        self.add_compact([compact(e) for e in examples])

    def sample(self, batch_size: int = 256, scores: bool = False):
        """Dense (states, policies, values, masks); scores=True also returns the score targets (NaN where missing)."""
        idx = random.sample(range(len(self.items)), min(batch_size, len(self.items)))
        n = len(idx)
        states = np.zeros((n, self.obs_dim), dtype=np.float32)
        policies = np.zeros((n, self.act_dim), dtype=np.float32)
        values = np.zeros(n, dtype=np.float32)
        masks = np.zeros((n, self.act_dim), dtype=bool)
        sc = np.full(n, np.nan, dtype=np.float32)
        for r, i in enumerate(idx):
            it = self.items[i]
            s, pi, pv, mi, v = it[:5]
            states[r], values[r] = s[:self.obs_dim], v       # stored observations may be longer (new inputs)
            policies[r, pi], masks[r, mi] = pv, True
            if len(it) > 5: sc[r] = it[5]
        return (states, policies, values, masks, sc) if scores else (states, policies, values, masks)

    def dump(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(dict(max_size=self.max_size, items=self.items, pos=self.pos, obs_dim=self.obs_dim,
                             act_dim=self.act_dim), f, protocol=4)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "CompactReplay":
        with open(path, "rb") as f:
            d = pickle.load(f)
        buf = cls(d["max_size"], d.get("obs_dim", OBS_DIM), d.get("act_dim", ACTION_DIM))
        buf.items, buf.pos = d["items"], d["pos"]
        return buf
