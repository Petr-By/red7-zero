"""Regression test: MCTSBot must NOT play the opponent's best move (sign bug found in experiment 000)."""
import random
from game.engine import play_full_game
from evaluation.bots import MCTSBot, RandomBot


def test_pure_mcts_beats_random():
    wins = 0
    for i in range(12):
        random.seed(i)                      # MCTSBot rollouts use the global RNG
        bot, rnd = MCTSBot(num_simulations=30), RandomBot(seed=i)
        a_first = i % 2 == 0
        r = play_full_game(bot, rnd, seed=i) if a_first else play_full_game(rnd, bot, seed=i)
        wins += r["winner"] == (0 if a_first else 1)
    assert wins >= 10, f"MCTSBot won only {wins}/12 against RandomBot (was 0/40 vs Greedy with the sign bug)"
