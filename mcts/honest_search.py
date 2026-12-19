"""Honest PUCT search for Red7: never looks at hidden cards (determinization / PIMC with network priors).

Why: mcts/search.py descends the TRUE state, so its tree uses the opponent's real hand (their legal actions, the
cards the network sees as "my hand" at opponent nodes), the real draw-deck order and real round-end values.
Experiment 001 measured that this kind of leak is worth ~97% win rate for UCT; experiment 004 measures it for PUCT.

How (per move, mover = root_state.current_player):
  1. ONE network call on the root. encode_state(root, mover) only contains the mover's own information
     (own hand, both palettes, canvas, scores, hand sizes, deck size), so the root priors are honest.
     The legal action set of the root depends only on public info plus the mover's hand, so it is the same in
     every sampled world (checked at run time: a mismatch would mean a leak and raises).
  2. Optional Dirichlet noise on those root priors, sampled once per move.
  3. K worlds are sampled with evaluation.uct_bots.determinize (everything the mover cannot see is re-dealt
     uniformly from the unseen cards). In each world a normal PUCT tree is run with num_simulations/K simulations.
     Inside a world, opponent nodes legitimately use the SAMPLED opponent hand: that is a guess, not a peek.
  4. Root visit counts of the K trees are summed and turned into the policy (same temperature rule as before).

Same API as MCTSSearch (search(state, add_noise) -> policy over ACTION_DIM), so it can be swapped into
SelfPlayWorker / AlphaZeroBot. Value convention, selection (PUCT), backup and terminal values are inherited
from MCTSSearch, so a strength gap against it is due to the information and not the implementation.

Known simplifications (backlog B-011): worlds are drawn uniformly (no belief update from the opponent's earlier
moves) and trees are separate per world (strategy fusion; IS-MCTS with one shared tree would reduce it).
Child states are created lazily (only when a child is first selected), which is much cheaper than the eager
expansion in MCTSSearch and does not change the result.
"""
from __future__ import annotations
import random
from typing import Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
import torch

from game.actions import legal_actions, legal_moves
from game.engine import step
from neural.encoder import encode_state, action_to_index, legal_action_mask, ACTION_DIM
from evaluation.uct_bots import determinize
from neural.fast_net import TorchEvaluator
from .search import MCTSSearch

if TYPE_CHECKING:
    from game.state import GameState
    from neural.network import Red7Net


class _HNode:
    """Search node with a lazily created state. Attribute names match MCTSNode so the inherited
    _select_child / _backpropagate work unchanged."""
    __slots__ = ("parent", "action", "_state", "children", "visit_count", "value_sum", "prior", "is_expanded")

    def __init__(self, parent=None, action=None, prior: float = 0.0, state=None):
        self.parent, self.action, self.prior, self._state = parent, action, prior, state
        self.children: Dict[int, "_HNode"] = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False

    @property
    def state(self):
        if self._state is None:
            self._state = step(self.parent.state, self.action)
        return self._state

    def value(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count else 0.0


class HonestMCTSSearch(MCTSSearch):
    def __init__(
        self,
        network: "Red7Net",
        num_simulations: int = 200,
        num_determinizations: int = 4,
        c_puct: float = 1.0,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        temperature: float = 1.0,
        device: str = "cpu",
        seed: Optional[int] = None,
        determinizer: Optional[Callable] = None,
        evaluator=None,
    ):
        super().__init__(network, num_simulations, c_puct, dirichlet_alpha, dirichlet_epsilon, temperature, device)
        self.num_determinizations = num_determinizations
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.determinizer = determinizer or determinize     # (state, random.Random) -> world; tests may override
        self.last_root_visits: Optional[np.ndarray] = None  # aggregated root visits of the last search (for tests/logs)
        # who evaluates positions: default = the torch network, one position at a time (original behaviour);
        # pass neural.fast_net.FastNet(network) for the fast numpy forward pass
        self.evaluator = evaluator or TorchEvaluator(network, device)

    # ------------------------------------------------------------------ public

    def search(self, root_state: "GameState", add_noise: bool = True) -> np.ndarray:
        """Run the search to completion, evaluating positions one at a time with self.evaluator."""
        gen = self.search_iter(root_state, add_noise)
        try:
            req = next(gen)
            while True:
                req = gen.send(self.evaluator.eval_batch([req[0]], [req[1]])[0])
        except StopIteration as stop:
            return stop.value

    def search_iter(self, root_state: "GameState", add_noise: bool = True):
        """The search as a generator. It yields evaluation requests (state, legal action indices) and expects
        (priors over those legal actions, value) to be sent back; it returns the policy. A driver can therefore
        advance many searches in lockstep and evaluate all their pending positions in ONE network batch
        (training/self_play.py: generate_games). The search itself is identical either way."""
        actions, idxs = legal_moves(root_state)
        priors, _ = yield (root_state, idxs)                      # honest: mover's own information only
        priors = np.asarray(priors, dtype=np.float64)
        if add_noise and len(priors) > 1:
            eps = self.dirichlet_epsilon
            priors = (1 - eps) * priors + eps * self.np_rng.dirichlet([self.dirichlet_alpha] * len(priors))

        idx_set = set(idxs.tolist())
        k = max(1, min(self.num_determinizations, self.num_simulations))
        base, rem = divmod(self.num_simulations, k)
        visits = np.zeros(ACTION_DIM, dtype=np.float32)
        for i in range(k):
            world = self.determinizer(root_state, self.rng)
            if set(legal_moves(world)[1].tolist()) != idx_set:
                raise RuntimeError("legal actions differ between the real root and a sampled world: hidden-info leak")
            root = _HNode(state=world)
            for a, idx, p in zip(actions, idxs.tolist(), priors):
                root.children[idx] = _HNode(parent=root, action=a, prior=float(p))
            root.is_expanded = True
            for _ in range(base + (1 if i < rem else 0)):
                yield from self._simulate_iter(root)
            for idx, child in root.children.items():
                visits[idx] += child.visit_count
        self.last_root_visits = visits
        return self._policy_from_visits(visits)

    # ---------------------------------------------------------------- internals

    def _simulate_iter(self, root: _HNode):
        node, path = root, [root]
        while node.is_expanded and not (node.state.game_over or node.state.round_over):
            _, node = self._select_child(node)
            path.append(node)
        s = node.state
        if s.game_over or s.round_over:
            value = self._terminal_value(s)
        else:
            actions, idxs = legal_moves(s)
            priors, value = yield (s, idxs)
            for a, idx, p in zip(actions, idxs.tolist(), priors):
                node.children[idx] = _HNode(parent=node, action=a, prior=float(p))
            node.is_expanded = True
        self._backpropagate(path, value)

    def _policy_from_visits(self, visits: np.ndarray) -> np.ndarray:
        if self.temperature == 0:
            tied = np.flatnonzero(visits == visits.max())          # random tie-break (index 0 = forfeit)
            policy = np.zeros(ACTION_DIM, dtype=np.float32)
            policy[int(self.np_rng.choice(tied))] = 1.0
            return policy
        v = visits ** (1.0 / self.temperature)
        total = v.sum()
        return v / total if total > 0 else v


def run_lockstep(gens, evaluator, batch: int = 16):
    """Drive generators that yield (state, legal_idx) evaluation requests and return their results in order.

    Up to `batch` generators are active at once; every round, all their pending requests are evaluated in one
    evaluator.eval_batch call and the answers sent back. A generator that returns hands back its return value.
    """
    results = [None] * len(gens)
    pending = list(range(len(gens)))[::-1]          # not started yet (pop from the end = in order)
    active = {}                                     # index -> its current request
    def start():
        while pending and len(active) < batch:
            i = pending.pop()
            try:
                active[i] = next(gens[i])
            except StopIteration as stop:
                results[i] = stop.value
    start()
    while active:
        ids = list(active)
        answers = evaluator.eval_batch([active[i][0] for i in ids], [active[i][1] for i in ids])
        for i, ans in zip(ids, answers):
            try:
                active[i] = gens[i].send(ans)
            except StopIteration as stop:
                results[i] = stop.value
                del active[i]
        start()
    return results
