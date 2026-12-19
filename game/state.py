"""GameState dataclass for Red7."""

from __future__ import annotations
import copy
from dataclasses import dataclass, field
from typing import List, Optional
from .cards import Card, Color


@dataclass
class GameState:
    palettes:       List[List[Card]]    # palettes[i]: player i's face-up palette
    hands:          List[List[Card]]    # hands[i]: player i's private hand
    canvas:         List[Card]          # stack; canvas[-1] is current rule card
    draw_deck:      List[Card]          # face-down remaining cards
    active:         List[bool]          # active[i]: still in this round?
    current_player: int                 # 0 or 1
    scores:         List[int]           # cumulative points across rounds
    score_piles:    List[List[Card]]    # cards permanently removed as score
    action_rules:   bool                # optional action rule variant enabled?
    round_over:     bool = False
    round_winner:   Optional[int] = None
    game_over:      bool = False
    game_winner:    Optional[int] = None
    TARGET_SCORE:   int = 40

    def current_rule(self) -> Color:
        return self.canvas[-1].color

    def opponent(self) -> int:
        return 1 - self.current_player

    def copy(self) -> GameState:
        """Deep copy — all mutable fields are copied. (Bypasses the dataclass __init__: this is the hot path of the
        search, ~2x faster than building the object field by field.)"""
        n = object.__new__(GameState)
        d = n.__dict__
        d.update(self.__dict__)
        d['palettes']    = [list(p) for p in self.palettes]
        d['hands']       = [list(h) for h in self.hands]
        d['canvas']      = list(self.canvas)
        d['draw_deck']   = list(self.draw_deck)
        d['active']      = list(self.active)
        d['scores']      = list(self.scores)
        d['score_piles'] = [list(sp) for sp in self.score_piles]
        return n

    def __repr__(self) -> str:
        rule = self.current_rule().name
        return (
            f"GameState(player={self.current_player}, rule={rule}, "
            f"scores={self.scores}, "
            f"palettes={[list(p) for p in self.palettes]}, "
            f"round_over={self.round_over}, game_over={self.game_over})"
        )
