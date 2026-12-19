"""Baseline bots for Red7 evaluation."""

from __future__ import annotations
import random
import numpy as np
from typing import List, TYPE_CHECKING

from game.cards import Card, Color
from game.actions import Action, FORFEIT, legal_actions
from game.rules import qualifying_cards, is_winning
from game.engine import step

if TYPE_CHECKING:
    from game.state import GameState
    from neural.network import Red7Net
    from neural.encoder import ActionEncoder
    from mcts.search import MCTSSearch


class BaseBot:
    def choose_action(self, state: 'GameState', legal: List[Action]) -> Action:
        raise NotImplementedError

    def name(self) -> str:
        raise NotImplementedError


class RandomBot(BaseBot):
    """Picks uniformly at random from legal non-forfeit actions."""

    def __init__(self, seed: int = None):
        self._rng = random.Random(seed)

    def choose_action(self, state: 'GameState', legal: List[Action]) -> Action:
        non_forfeit = [a for a in legal if a.action_type != 'forfeit']
        if non_forfeit:
            return self._rng.choice(non_forfeit)
        return FORFEIT

    def name(self) -> str:
        return 'RandomBot'


class GreedyBot(BaseBot):
    """
    Picks the action that maximises immediate position strength.

    Scoring heuristic (evaluated after hypothetical action):
      1. Prefer winning by largest qualifying-card-count margin
      2. Tie: prefer highest qualifying card
      3. Bonus for triggering the advanced draw rule
    """

    def choose_action(self, state: 'GameState', legal: List[Action]) -> Action:
        non_forfeit = [a for a in legal if a.action_type != 'forfeit']
        if not non_forfeit:
            return FORFEIT

        def score_action(action: Action):
            sim  = step(state, action)
            cp   = state.current_player
            opp  = state.opponent()
            rule = sim.current_rule()
            my_q   = qualifying_cards(sim.palettes[cp],  rule)
            opp_q  = qualifying_cards(sim.palettes[opp], rule)
            margin = len(my_q) - len(opp_q)
            best   = max(my_q) if my_q else Card(1, Color.VIOLET)
            # Bonus for triggering advanced draw
            c_card = action.canvas_card or (action.hand_card if action.action_type == 'canvas' else None)
            draw_bonus = 0.1 if c_card and c_card.number > len(sim.palettes[cp]) else 0.0
            return (margin, best, draw_bonus)

        return max(non_forfeit, key=score_action)

    def name(self) -> str:
        return 'GreedyBot'


class MCTSBot(BaseBot):
    """ORACLE pure MCTS: UCT + random rollouts, no neural network, and it CHEATS.

    It searches the TRUE state, so it sees the opponent's hand and the draw-deck order. Use it only as a
    reference ceiling ("what a player who knows the hidden cards could do"), never as a fair yardstick for
    an honest agent (experiment 001: same-budget cheater beats the honest search ~97%).
    Since 2026-10-12 this is a thin wrapper around evaluation.uct_bots.UCTBot(mode="true"); the old
    separate implementation (which had a sign bug, exp 000) was removed. `rollout_depth` is kept for
    backwards compatibility and ignored (rollouts are 30 plies).
    """

    def __init__(self, num_simulations: int = 200, rollout_depth: int = 30):
        from evaluation.uct_bots import UCTBot
        self.num_simulations = num_simulations
        # seed from the global RNG so random.seed(...) in tests/scripts makes runs reproducible
        self._bot = UCTBot(sims=num_simulations, mode="true", seed=random.randrange(2 ** 32))

    def choose_action(self, state: 'GameState', legal: List[Action]) -> Action:
        return self._bot.choose_action(state, legal)

    def name(self) -> str:
        return f'OracleMCTS(n={self.num_simulations})'


class AlphaZeroBot(BaseBot):
    """Full AlphaZero: MCTS guided by neural network."""

    def __init__(self, network: 'Red7Net', num_simulations: int = 800):
        from mcts.search import MCTSSearch
        self.mcts = MCTSSearch(network, num_simulations=num_simulations,
                               temperature=0)

    def choose_action(self, state: 'GameState', legal: List[Action]) -> Action:
        from neural.encoder import index_to_action
        policy    = self.mcts.search(state, add_noise=False)
        best_idx  = int(np.argmax(policy))
        return index_to_action(best_idx)

    def name(self) -> str:
        return 'AlphaZeroBot'
