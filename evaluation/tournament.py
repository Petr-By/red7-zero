"""Round-robin tournament runner."""

from __future__ import annotations
import numpy as np
from typing import List, Optional, TYPE_CHECKING

from game.engine import play_full_game

if TYPE_CHECKING:
    from evaluation.bots import BaseBot
    from evaluation.elo import ELOSystem


def match(
    bot_a: 'BaseBot',
    bot_b: 'BaseBot',
    num_games: int = 100,
    action_rules: bool = False,
    verbose: bool = False,
) -> dict:
    """Play num_games between bot_a and bot_b, alternating who goes first."""
    results = {'wins_a': 0, 'wins_b': 0, 'draws': 0,
               'avg_rounds': 0.0, 'avg_score_a': 0.0, 'avg_score_b': 0.0}

    for i in range(num_games):
        if i % 2 == 0:
            result = play_full_game(bot_a, bot_b, action_rules=action_rules, seed=i)
            if result['winner'] == 0:
                results['wins_a'] += 1
            elif result['winner'] == 1:
                results['wins_b'] += 1
            else:
                results['draws'] += 1
            results['avg_score_a'] += result['scores'][0]
            results['avg_score_b'] += result['scores'][1]
        else:
            result = play_full_game(bot_b, bot_a, action_rules=action_rules, seed=i)
            if result['winner'] == 0:
                results['wins_b'] += 1
            elif result['winner'] == 1:
                results['wins_a'] += 1
            else:
                results['draws'] += 1
            results['avg_score_a'] += result['scores'][1]
            results['avg_score_b'] += result['scores'][0]

        results['avg_rounds'] += result['rounds']

        if verbose and (i + 1) % 10 == 0:
            wr = results['wins_a'] / (i + 1) * 100
            print(f"  Game {i+1:3d}: {bot_a.name()} win rate = {wr:.1f}%")

    n = num_games
    results['avg_rounds']  /= n
    results['avg_score_a'] /= n
    results['avg_score_b'] /= n
    results['win_rate_a']   = results['wins_a'] / n
    return results


def round_robin_tournament(
    bots: List['BaseBot'],
    num_games_per_pair: int = 100,
    elo_system: Optional['ELOSystem'] = None,
    action_rules: bool = False,
) -> None:
    """Every bot plays every other bot num_games_per_pair times."""
    n          = len(bots)
    win_matrix = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(i + 1, n):
            print(f"\n[MATCH] {bots[i].name()} vs {bots[j].name()}")
            result = match(bots[i], bots[j], num_games_per_pair,
                           action_rules=action_rules, verbose=True)
            win_matrix[i][j] = result['wins_a']
            win_matrix[j][i] = result['wins_b']

            if elo_system:
                for _ in range(result['wins_a']):
                    elo_system.update(bots[i].name(), bots[j].name())
                for _ in range(result['wins_b']):
                    elo_system.update(bots[j].name(), bots[i].name())

            wr = result['win_rate_a'] * 100
            print(f"  Result: {bots[i].name()} {wr:.1f}% | "
                  f"{bots[j].name()} {100-wr:.1f}%")
            print(f"  Avg rounds/game: {result['avg_rounds']:.1f}")

    # Print win matrix
    names = [b.name() for b in bots]
    print("\n[WIN MATRIX] (row = winner)")
    header = f"{'':20}" + "".join(f"{nm:>14}" for nm in names)
    print(header)
    for i, nm in enumerate(names):
        row = f"{nm:<20}" + "".join(f"{win_matrix[i][j]:>14}" for j in range(n))
        print(row)

    if elo_system:
        elo_system.print_leaderboard()
