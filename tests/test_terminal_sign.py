"""Regression test for L-015: the AZ search must not treat forfeiting as attractive (terminal-value sign)."""
import numpy as np
import torch

from game.actions import FORFEIT
from game.engine import step
from mcts.search import MCTSSearch
from mcts.honest_search import HonestMCTSSearch
from neural.network import Red7Net
from tests.test_honest_search import _some_states


def test_terminal_value_is_from_the_view_of_the_player_to_move():
    """After a forfeit the engine leaves current_player on the forfeiter. The tree treats node values as the view of
    the OPPONENT of the last mover (the winner of the round), so the terminal value must be positive for the winner
    (scores favour the winner, so tanh(diff) > 0) and a game win must be +1."""
    net = Red7Net().eval()
    for s in _some_states(10):
        c = step(s, FORFEIT)
        assert c.round_over and c.round_winner == 1 - s.current_player
        assert MCTSSearch(net, 1)._terminal_value(c) > 0
    c.game_over, c.game_winner = True, c.round_winner
    assert MCTSSearch(net, 1)._terminal_value(c) == 1.0


def test_untrained_search_does_not_prefer_forfeit():
    """Before the fix the untrained net search chose forfeit in 39/39 positions (leaky) and 20-39/39 (honest)."""
    torch.manual_seed(0)
    net = Red7Net().eval()
    states = _some_states(12)
    leaky = sum(int(np.argmax(MCTSSearch(net, 40, temperature=0).search(s, add_noise=False))) == 0 for s in states)
    honest = sum(int(np.argmax(HonestMCTSSearch(net, 40, 4, temperature=0, seed=1).search(s, add_noise=False))) == 0
                 for s in states)
    assert leaky <= 1 and honest <= 1, (leaky, honest)
