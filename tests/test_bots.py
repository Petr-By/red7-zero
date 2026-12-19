"""Bot sanity tests."""

import pytest
from game import new_game, legal_actions, step
from game.actions import FORFEIT
from evaluation.bots import RandomBot, GreedyBot, MCTSBot


def _play_n_moves(bot, n=20, seed=0):
    state = new_game(seed=seed)
    for _ in range(n):
        if state.game_over or state.round_over:
            break
        actions = legal_actions(state)
        action  = bot.choose_action(state, actions)
        assert action in actions, f"{bot.name()} chose illegal action"
        state = step(state, action)
    return state


def test_random_bot_legal_moves():
    bot = RandomBot(seed=42)
    _play_n_moves(bot, n=30)


def test_greedy_bot_legal_moves():
    bot = GreedyBot()
    _play_n_moves(bot, n=30)


def test_mcts_bot_legal_moves():
    bot = MCTSBot(num_simulations=20)
    _play_n_moves(bot, n=10)


def test_random_bot_full_game():
    from game.engine import play_full_game
    bot = RandomBot(seed=1)
    result = play_full_game(bot, bot, seed=1)
    assert result['winner'] in (0, 1)
    assert result['rounds'] >= 1


def test_greedy_bot_full_game():
    from game.engine import play_full_game
    result = play_full_game(GreedyBot(), RandomBot(seed=5), seed=5)
    assert result['winner'] in (0, 1)
