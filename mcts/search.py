"""
MCTS search with PUCT for Red7 AlphaZero.

Algorithm:
  1. Expand root with network priors
  2. For each simulation: select → expand+evaluate → backpropagate
  3. Return visit-count distribution as policy
"""

from __future__ import annotations
import math
import numpy as np
import torch
from typing import List, Optional, Tuple, TYPE_CHECKING

from game.actions import legal_actions
from game.engine import step
from neural.encoder import (encode_state, action_to_index, legal_action_mask,
                             ACTION_DIM)

from .node import MCTSNode

if TYPE_CHECKING:
    from game.state import GameState
    from neural.network import Red7Net


class MCTSSearch:
    def __init__(
        self,
        network: 'Red7Net',
        num_simulations: int = 200,
        c_puct: float = 1.0,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        temperature: float = 1.0,
        device: str = 'cpu',
    ):
        self.network           = network
        self.num_simulations   = num_simulations
        self.c_puct            = c_puct
        self.dirichlet_alpha   = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.temperature       = temperature
        self.device            = device

    def search(self, root_state: 'GameState', add_noise: bool = True) -> np.ndarray:
        """
        Run MCTS from root_state.
        Returns policy vector π (visit-count distribution over ACTION_DIM).

        Value convention (flip-based):
          - Network / terminal value is always from the CURRENT NODE's player's perspective.
          - Backpropagation flips the sign at each level so every node accumulates
            values from ITS OWN player's perspective.
          - Selection uses  -child.Q + U  because child.Q is from the child's
            player's perspective (the opponent), so negating gives the parent's value.
        """
        root = MCTSNode(state=root_state)
        self._evaluate_and_expand(root)

        if add_noise:
            self._add_dirichlet_noise(root)

        for _ in range(self.num_simulations):
            node        = root
            search_path = [node]

            # Selection
            while not node.is_leaf():
                action_idx, node = self._select_child(node)
                search_path.append(node)

            # Expansion + evaluation
            if node.state.game_over or node.state.round_over:
                value = self._terminal_value(node.state)
            else:
                value = self._evaluate_and_expand(node)

            # Backpropagation
            self._backpropagate(search_path, value)

        return self._compute_policy(root)

    # -----------------------------------------------------------------------

    def _evaluate_and_expand(self, node: MCTSNode) -> float:
        """Call network on node's state; create child nodes with priors."""
        pov   = node.state.current_player
        state_enc = encode_state(node.state, pov)
        state_t   = torch.tensor(state_enc, dtype=torch.float32,
                                 device=self.device).unsqueeze(0)

        self.network.eval()
        with torch.no_grad():
            policy_logits, value_t = self.network(state_t)

        # Mask illegal actions
        mask = legal_action_mask(node.state, pov)
        logits_np = policy_logits.squeeze(0).cpu().numpy()
        logits_np[~mask] = -1e9
        priors = self._softmax(logits_np)

        # Create child nodes for all legal actions
        actions = legal_actions(node.state)
        for action in actions:
            idx         = action_to_index(action)
            child_state = step(node.state, action)
            child       = MCTSNode(
                state  = child_state,
                parent = node,
                action = action,
                prior  = float(priors[idx]),
            )
            node.children[idx] = child

        node.is_expanded = True
        return float(value_t.item())

    def _select_child(self, node: MCTSNode) -> Tuple[int, MCTSNode]:
        """Select child using PUCT formula.

        child.value() is from the CHILD's player's perspective (the opponent of
        the current node's player).  Negate it so we maximise from the CURRENT
        player's perspective: score = -child.Q + U.
        """
        best_score = -float('inf')
        best_idx   = None
        best_child = None

        sqrt_parent = math.sqrt(max(node.visit_count, 1))

        for action_idx, child in node.children.items():
            q = -child.value()          # negate: child's Q is from opponent's POV
            u = (self.c_puct * child.prior * sqrt_parent
                 / (1 + child.visit_count))
            score = q + u
            if score > best_score:
                best_score = score
                best_idx   = action_idx
                best_child = child

        return best_idx, best_child

    def _backpropagate(
        self,
        search_path: List[MCTSNode],
        value: float,
    ) -> None:
        """Backpropagate value up the search path, flipping sign at each step.

        Each node accumulates values from ITS OWN current player's perspective.
        Because turns alternate, the value must be negated as we move from child
        to parent.
        """
        for node in reversed(search_path):
            node.visit_count += 1
            node.value_sum   += value
            value = -value              # flip for the next node up (parent's player)

    def _add_dirichlet_noise(self, root: MCTSNode) -> None:
        """Add Dirichlet noise to root's priors to encourage exploration."""
        if not root.children:
            return
        n     = len(root.children)
        noise = np.random.dirichlet([self.dirichlet_alpha] * n)
        eps   = self.dirichlet_epsilon
        for i, child in enumerate(root.children.values()):
            child.prior = (1 - eps) * child.prior + eps * noise[i]

    def _terminal_value(self, state: 'GameState') -> float:
        """Return value from state.current_player's perspective.

        In the engine, current_player is NOT advanced when a round/game ends,
        so it still points to the player who made the last move (typically the
        forfeiter).  The tree's convention (see search()) is that a node's value
        is from the view of the player to move at that node, i.e. the OPPONENT
        of the last mover; backprop flips the sign for the parent.  So the
        perspective here must be 1 - current_player.  (Reading it from
        current_player flipped the sign and made forfeiting look attractive:
        L-015, exp 004, fixed 2026-10-13.)
        """
        pov = 1 - state.current_player
        if state.game_over:
            return 1.0 if state.game_winner == pov else -1.0
        if state.round_over:
            diff = state.scores[pov] - state.scores[1 - pov]
            return float(np.tanh(diff / 20.0))
        return 0.0

    def _compute_policy(self, root: MCTSNode) -> np.ndarray:
        visits = np.zeros(ACTION_DIM, dtype=np.float32)
        for action_idx, child in root.children.items():
            visits[action_idx] = child.visit_count

        if self.temperature == 0:
            # Break ties randomly to avoid systematic bias toward low indices
            # (index 0 = forfeit would always be chosen on ties with plain argmax)
            max_visits = visits.max()
            tied = np.flatnonzero(visits == max_visits)
            best   = int(np.random.choice(tied))
            policy = np.zeros(ACTION_DIM, dtype=np.float32)
            policy[best] = 1.0
            return policy

        visits_temp = visits ** (1.0 / self.temperature)
        total = visits_temp.sum()
        if total == 0:
            return visits_temp
        return visits_temp / total

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()
