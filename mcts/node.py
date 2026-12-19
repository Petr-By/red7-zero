"""MCTSNode for Red7 AlphaZero tree search."""

from __future__ import annotations
from typing import Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from game.state import GameState
    from game.actions import Action


class MCTSNode:
    __slots__ = ['state', 'parent', 'action', 'children',
                 'visit_count', 'value_sum', 'prior', 'is_expanded']

    def __init__(
        self,
        state: 'GameState',
        parent: Optional['MCTSNode'] = None,
        action: Optional['Action'] = None,
        prior: float = 0.0,
    ):
        self.state:       'GameState'             = state
        self.parent:      Optional[MCTSNode]      = parent
        self.action:      Optional['Action']      = action
        self.children:    Dict[int, MCTSNode]     = {}   # action_idx → child
        self.visit_count: int                     = 0
        self.value_sum:   float                   = 0.0
        self.prior:       float                   = prior
        self.is_expanded: bool                    = False

    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_leaf(self) -> bool:
        return not self.is_expanded or self.state.game_over or self.state.round_over

    def __repr__(self) -> str:
        return (f"MCTSNode(N={self.visit_count}, Q={self.value():.3f}, "
                f"P={self.prior:.3f}, children={len(self.children)})")
