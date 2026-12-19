"""ELO rating system for Red7 bots."""

from typing import Dict, List, Tuple


class ELOSystem:
    def __init__(self, k_factor: float = 32, initial_rating: float = 1000.0):
        self.ratings: Dict[str, float] = {}
        self.k       = k_factor
        self.initial = initial_rating

    def get_rating(self, name: str) -> float:
        return self.ratings.get(name, self.initial)

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def update(self, winner: str, loser: str, draw: bool = False) -> None:
        ra = self.get_rating(winner)
        rb = self.get_rating(loser)
        ea = self.expected_score(ra, rb)
        eb = self.expected_score(rb, ra)
        sa, sb = (0.5, 0.5) if draw else (1.0, 0.0)
        self.ratings[winner] = ra + self.k * (sa - ea)
        self.ratings[loser]  = rb + self.k * (sb - eb)

    def update_from_result(self, result: dict, name0: str, name1: str) -> None:
        w = result.get('winner')
        if w == 0:
            self.update(name0, name1)
        elif w == 1:
            self.update(name1, name0)
        else:
            self.update(name0, name1, draw=True)

    def leaderboard(self) -> List[Tuple[str, float]]:
        return sorted(self.ratings.items(), key=lambda x: -x[1])

    def print_leaderboard(self) -> None:
        print(f"\n{'='*40}")
        print(f"{'Bot':<25} {'ELO':>8}")
        print(f"{'='*40}")
        for name, rating in self.leaderboard():
            print(f"{name:<25} {rating:>8.1f}")
        print(f"{'='*40}\n")
