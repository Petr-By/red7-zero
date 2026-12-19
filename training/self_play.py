"""Self-play data generation for Red7 AlphaZero."""

from __future__ import annotations
import numpy as np
from typing import List, Optional, Tuple, TYPE_CHECKING

from game.engine import new_game, new_round, step
from game.actions import legal_actions
from neural.encoder import encode_state, action_to_index, legal_action_mask, index_to_action, ACTION_DIM

if TYPE_CHECKING:
    from neural.network import Red7Net
    from mcts.search import MCTSSearch


class SelfPlayWorker:
    """
    Generates training examples by playing full games using MCTS.

    Each example: (state_encoding, policy_target, value_target, action_mask)
      state_encoding: (208,) float32
      policy_target:  (2500,) float32  — MCTS visit-count distribution
      value_target:   float32          — game outcome {-1, 0, 1} from that player's POV
      action_mask:    (2500,) bool
    """

    def __init__(
        self,
        network: 'Red7Net',
        num_simulations: int = 200,
        action_rules: bool = False,
        temperature_threshold: int = 30,
        device: str = 'cpu',
        num_determinizations: int = 0,
        value_mode: str = 'game',
        value_lambda: float = 0.5,
        evaluator=None,
    ):
        self.network               = network
        self.num_simulations       = num_simulations
        self.action_rules          = action_rules
        self.temperature_threshold = temperature_threshold
        self.device                = device
        # 0 = old search on the TRUE state (sees hidden cards); K > 0 = honest search over K sampled worlds
        self.num_determinizations  = num_determinizations
        # value target for every position: 'game' = +-1 final game winner (original; one label for ~50 positions),
        # 'round' = tanh(score diff at the end of THAT round / 20) (same quantity the tree uses at round end),
        # 'mix' = (1 - value_lambda) * round + value_lambda * game
        assert value_mode in ('game', 'round', 'mix')
        self.value_mode            = value_mode
        self.value_lambda          = value_lambda
        # who evaluates positions for the honest search (K > 0): None = the torch network, one position at a time
        # (original behaviour); neural.fast_net.FastNet(network) = fast numpy forward, batched across games
        self.evaluator             = evaluator

    def generate_game(self, seed: Optional[int] = None) -> List[Tuple]:
        """
        Play one full game (possibly multiple rounds) and return training examples.
        """
        return self.generate_games([seed], batch=1)[0]

    def generate_games(self, seeds, batch: int = 16) -> List[List[Tuple]]:
        """Play several games at once. Up to `batch` games advance in lockstep and all positions they need
        evaluated at the same moment go through ONE network batch. Each game keeps its own random streams,
        so its result does not depend on `batch` (up to float rounding in the batched matmul)."""
        from mcts.honest_search import run_lockstep
        from neural.fast_net import TorchEvaluator
        ev = self.evaluator or TorchEvaluator(self.network, self.device)
        return run_lockstep([self._game_iter(sd) for sd in seeds], ev, batch)

    def _game_iter(self, seed: Optional[int] = None):
        """One game as a generator that yields evaluation requests (see HonestMCTSSearch.search_iter)."""
        from mcts.search import MCTSSearch
        from mcts.honest_search import HonestMCTSSearch

        state      = new_game(action_rules=self.action_rules, seed=seed)
        game_history: List[Tuple] = []   # (state_enc, policy, pov, mask, round_idx)
        round_scores: List[Tuple] = []   # cumulative scores at the end of each round
        move_count = 0
        import random
        rng = random.Random(seed)
        act_rng = np.random.default_rng(seed)     # local RNG: reproducible and safe in parallel workers

        while not state.game_over:
            while not state.round_over:
                pov = state.current_player
                τ   = 1.0 if move_count < self.temperature_threshold else 0.0

                if self.num_determinizations > 0:
                    mcts = HonestMCTSSearch(
                        network         = self.network,
                        num_simulations = self.num_simulations,
                        num_determinizations = self.num_determinizations,
                        temperature     = τ,
                        device          = self.device,
                        seed            = rng.randrange(2 ** 31),
                        evaluator       = self.evaluator,
                    )
                else:
                    mcts = MCTSSearch(
                        network        = self.network,
                        num_simulations = self.num_simulations,
                        temperature    = τ,
                        device         = self.device,
                    )
                if self.num_determinizations > 0:
                    policy = yield from mcts.search_iter(state, add_noise=True)
                else:
                    policy = mcts.search(state, add_noise=True)

                state_enc = encode_state(state, pov)
                mask      = legal_action_mask(state, pov)
                game_history.append((state_enc, policy, pov, mask, len(round_scores)))

                # Sample action from policy
                p64        = policy.astype(np.float64); p64 /= p64.sum()
                action_idx = int(act_rng.choice(ACTION_DIM, p=p64))
                action     = index_to_action(action_idx)

                state = step(state, action)
                move_count += 1

            round_scores.append(tuple(state.scores))
            if not state.game_over:
                state = new_round(existing_state=state,
                                  seed=rng.randint(0, 2**32))

        # Assign value targets (see value_mode)
        winner   = state.game_winner
        examples = []
        for (state_enc, policy, pov, mask, r) in game_history:
            game_v  = 0.0 if winner is None else (1.0 if winner == pov else -1.0)
            sc      = round_scores[r]
            round_v = float(np.tanh((sc[pov] - sc[1 - pov]) / 20.0))
            value   = {'game': game_v, 'round': round_v,
                       'mix': (1 - self.value_lambda) * round_v + self.value_lambda * game_v}[self.value_mode]
            examples.append((state_enc, policy, np.float32(value), mask))

        return examples
