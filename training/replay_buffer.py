"""Experience replay buffer for AlphaZero training."""

import random
from collections import deque
from typing import List, Tuple
import numpy as np


class ReplayBuffer:
    """
    Circular buffer storing (state, policy, value, mask) tuples.

    state:  (208,) float32
    policy: (2500,) float32  — MCTS visit distribution
    value:  float32          — game outcome {-1, 0, 1}
    mask:   (2500,) bool     — legal action mask at that state
    """

    def __init__(self, max_size: int = 100_000):
        self.buffer: deque = deque(maxlen=max_size)

    def add(self, examples: List[Tuple]) -> None:
        """Add a list of (state, policy, value, mask) tuples."""
        self.buffer.extend(examples)

    def sample(self, batch_size: int = 256) -> Tuple[np.ndarray, ...]:
        """
        Sample a random batch.
        Returns (states, policies, values, masks) as numpy arrays.
        """
        batch    = random.sample(list(self.buffer), min(batch_size, len(self.buffer)))
        states   = np.array([e[0] for e in batch], dtype=np.float32)
        policies = np.array([e[1] for e in batch], dtype=np.float32)
        values   = np.array([e[2] for e in batch], dtype=np.float32)
        masks    = np.array([e[3] for e in batch], dtype=bool)
        return states, policies, values, masks

    def __len__(self) -> int:
        return len(self.buffer)
