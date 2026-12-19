"""AlphaZero bot whose honest search runs in the Rust core (r7core). Same behaviour as HonestAZBot (greedy on visit
counts, no root noise), a few times faster per decision."""
from __future__ import annotations
from typing import List, Optional

import numpy as np

from game.actions import Action
from game.cards import Card
from evaluation.bots import BaseBot


def _cid(c: Card) -> int:
    return (c.number - 1) * 7 + int(c.color)


def _mask(cards) -> int:
    m = 0
    for c in cards:
        m |= 1 << _cid(c)
    return m


def to_rust(s):
    """Python GameState -> r7core.RState (card id = (number-1)*7 + color)."""
    import r7core
    return r7core.RState(
        [_mask(s.hands[0]), _mask(s.hands[1])], [_mask(s.palettes[0]), _mask(s.palettes[1])],
        [_mask(s.score_piles[0]), _mask(s.score_piles[1])], _cid(s.canvas[-1]), _mask(s.canvas[1:]),
        [_cid(c) for c in s.draw_deck], list(s.active), s.current_player, list(s.scores),
        s.round_over, s.game_over, -1 if s.game_winner is None else s.game_winner)


class RustHonestAZBot(BaseBot):
    def __init__(self, network, num_simulations: int = 200, num_determinizations: int = 4, c_puct: float = 1.0,
                 seed: Optional[int] = None):
        import r7core
        from neural.fast_net import FastNet
        network.eval()
        self.fast = FastNet(network)
        self.sims, self.K = num_simulations, num_determinizations
        self.searcher = r7core.Searcher(sims=num_simulations, k=num_determinizations, c_puct=c_puct, temp=0.0,
                                        noise=False, seed=0 if seed is None else int(seed))

    def _eval1(self, obs: np.ndarray, legal):
        f = self.fast
        p, v = f.trunk(obs[None, :])
        idx = np.asarray(legal, dtype=np.int64)
        lg = f.P2T[idx] @ p[0] + f.pb2[idx]
        e = np.exp(lg - lg.max())
        return (e / e.sum()).astype(np.float32), float(v[0])

    def choose_action(self, state, legal: List[Action]) -> Action:
        from neural.encoder import index_to_action
        if len(legal) == 1:
            return legal[0]
        obs, lg = self.searcher.begin(to_rust(state))
        while True:
            pri, val = self._eval1(obs, lg)
            nxt = self.searcher.answer(pri, val)
            if nxt is None:
                break
            obs, lg = nxt
        idx, pol, leaks = self.searcher.result()
        if leaks:
            raise RuntimeError("hidden-information leak warning in the Rust search")
        return index_to_action(int(idx[int(np.argmax(pol))]))

    def name(self) -> str:
        return f"RustHonestAZ(n={self.sims},K={self.K})"
