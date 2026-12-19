"""MCTS correctness tests."""

import numpy as np
import pytest
import torch
from game import Card, Color, new_game
from game import RED, VIOLET, GREEN
from game.actions import Action
from neural.encoder import ActionEncoder, ACTION_DIM, legal_action_mask
from neural.network import Red7Net
from mcts.search import MCTSSearch
from mcts.node import MCTSNode


def test_mcts_returns_valid_policy():
    """Policy must be a valid probability distribution over legal actions."""
    net   = Red7Net()
    net.eval()
    state = new_game(seed=7)
    mcts  = MCTSSearch(net, num_simulations=20)
    policy = mcts.search(state, add_noise=False)

    assert policy.shape == (ACTION_DIM,)
    assert abs(float(policy.sum()) - 1.0) < 1e-4
    assert np.all(policy >= 0)

    # Only legal actions should have non-zero probability
    mask = legal_action_mask(state, state.current_player)
    assert np.all(policy[~mask] == 0.0)


def test_mcts_policy_sums_to_one():
    net   = Red7Net()
    state = new_game(seed=3)
    mcts  = MCTSSearch(net, num_simulations=10)
    for _ in range(3):
        policy = mcts.search(state, add_noise=False)
        assert abs(float(policy.sum()) - 1.0) < 1e-4


def test_mcts_greedy_action_is_legal():
    """The selected greedy action (argmax) must be legal."""
    from neural.encoder import index_to_action
    from game.actions import legal_actions
    net   = Red7Net()
    state = new_game(seed=11)
    mcts  = MCTSSearch(net, num_simulations=20, temperature=0)
    policy = mcts.search(state, add_noise=False)
    best_action = index_to_action(int(np.argmax(policy)))
    legal = legal_actions(state)
    assert best_action in legal
