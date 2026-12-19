"""AlphaZero-style bots that use the honest search (see mcts/honest_search.py)."""
from __future__ import annotations
from typing import List, Optional, TYPE_CHECKING

import numpy as np

from game.actions import Action
from evaluation.bots import BaseBot

if TYPE_CHECKING:
    from game.state import GameState
    from neural.network import Red7Net


class HonestAZBot(BaseBot):
    """PUCT + network over K sampled worlds: sees only what the mover can see. Greedy on visit counts."""

    def __init__(self, network: "Red7Net", num_simulations: int = 200, num_determinizations: int = 4,
                 c_puct: float = 1.0, seed: Optional[int] = None, fast: bool = True):
        from mcts.honest_search import HonestMCTSSearch
        from neural.fast_net import FastNet
        network.eval()
        # fast=True: numpy eval-mode copy of the weights (same outputs to ~1e-6, ~3x faster per decision)
        evaluator = FastNet(network) if fast else None
        self.sims, self.K = num_simulations, num_determinizations
        self.search = HonestMCTSSearch(network, num_simulations=num_simulations,
                                       num_determinizations=num_determinizations, c_puct=c_puct,
                                       temperature=0, seed=seed, evaluator=evaluator)

    def choose_action(self, state: "GameState", legal: List[Action]) -> Action:
        from neural.encoder import index_to_action
        if len(legal) == 1:
            return legal[0]
        return index_to_action(int(np.argmax(self.search.search(state, add_noise=False))))

    def name(self) -> str:
        return f"HonestAZ(n={self.sims},K={self.K})"
