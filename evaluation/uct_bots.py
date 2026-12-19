"""UCT bots for Red7 with an explicit switch for hidden-information handling.

UCTBot(cheat=True)   searches the TRUE state: it sees the opponent's hand and the draw-deck order.
                     This is what the repo's MCTS (mcts/search.py, MCTSBot) effectively does.
UCTBot(cheat=False)  "fair": at every decision it samples K worlds consistent with what the mover can see
                     (own hand, both palettes, played canvas cards, score piles), runs UCT in each and
                     adds up the root visit counts (PIMC / determinization). Same total simulation budget.

One shared search code path, so any strength gap is due to the information, not the implementation.
Value convention: node.w is stored from the view of node.mover (the player who made the move into the node).
"""
from __future__ import annotations
import math
import random
from typing import Dict, List, Optional

from game.cards import make_deck
from game.actions import Action, FORFEIT, legal_actions
from game.engine import step
from evaluation.bots import BaseBot


def determinize(state, rng: random.Random):
    """Return a copy of `state` where everything the mover cannot see is re-sampled.

    Hidden = opponent hand + draw-deck order. Known = mover's hand, both palettes, canvas[1:], score piles
    (canvas[0] is the 'You Are Playing Red' reference card, not a deck card, although the engine stores it as Red 7).
    """
    me, opp = state.current_player, 1 - state.current_player
    known = set(state.hands[me])
    for pal in state.palettes:
        known.update(pal)
    known.update(state.canvas[1:])
    for sp in state.score_piles:
        known.update(sp)
    pool = [c for c in make_deck() if c not in known]
    k = min(len(state.hands[opp]), len(pool))
    rng.shuffle(pool)
    w = state.copy()
    w.hands[opp] = pool[:k]
    w.draw_deck = pool[k:]
    return w


class _Node:
    __slots__ = ("state", "parent", "action", "mover", "children", "untried", "n", "w")

    def __init__(self, state, parent=None, action=None, mover=None):
        self.state, self.parent, self.action, self.mover = state, parent, action, mover
        self.children: List[_Node] = []
        self.untried = [] if _terminal(state) else None  # None = not generated yet
        self.n = 0
        self.w = 0.0


def _terminal(state) -> bool:
    return bool(state.round_over or state.game_over)


def _rollout(state, me: int, rng: random.Random, depth: int = 30) -> float:
    s = state
    for _ in range(depth):
        if _terminal(s):
            break
        non_f = [a for a in legal_actions(s) if a.action_type != "forfeit"]
        s = step(s, rng.choice(non_f) if non_f else FORFEIT)
    return math.tanh((s.scores[me] - s.scores[1 - me]) / 20.0)


def search(root_state, sims: int, rng: random.Random, c: float = math.sqrt(2)) -> Dict[Action, tuple]:
    """UCT with random rollouts. Returns {root action: (visits, summed value for the root player)}."""
    me = root_state.current_player
    root = _Node(root_state)
    for _ in range(sims):
        node = root
        # selection
        while True:
            if node.untried is None:
                node.untried = [] if _terminal(node.state) else legal_actions(node.state)
            if node.untried or not node.children:
                break
            lg = math.log(node.n + 1)
            node = max(node.children, key=lambda ch: ch.w / ch.n + c * math.sqrt(lg / ch.n))
        # expansion
        if node.untried:
            a = node.untried.pop(rng.randrange(len(node.untried)))
            child = _Node(step(node.state, a), node, a, mover=node.state.current_player)
            node.children.append(child)
            node = child
        # simulation + backprop (value seen from `me`, flipped for the opponent's moves)
        v = _rollout(node.state, me, rng)
        while node is not None:
            node.n += 1
            if node.mover is not None:
                node.w += v if node.mover == me else -v
            node = node.parent
    return {ch.action: (ch.n, ch.w) for ch in root.children}


class UCTBot(BaseBot):
    """mode: 'true'       one tree on the true state (cheats: sees opponent hand + deck order)
             'true_split' K trees on the TRUE state, sims/K each (control: same budget split as 'fair', no info loss)
             'fair'       K trees on K sampled worlds (sees only public info + own hand)
       agg:  'visits' sum of root visit counts | 'value' pooled mean value per action (sum w / sum n)"""

    def __init__(self, sims: int = 50, mode: str = "true", determinizations: int = 10, agg: str = "visits",
                 c: float = math.sqrt(2), seed: Optional[int] = None):
        assert mode in ("true", "true_split", "fair") and agg in ("visits", "value")
        self.sims, self.mode, self.K, self.agg, self.c = sims, mode, determinizations, agg, c
        self.rng = random.Random(seed)

    def choose_action(self, state, legal: List[Action]) -> Action:
        if len(legal) == 1:
            return legal[0]
        k = 1 if self.mode == "true" else max(1, min(self.K, self.sims))
        per = max(1, self.sims // k)
        n_tot: Dict[Action, int] = {}
        w_tot: Dict[Action, float] = {}
        for _ in range(k):
            world = determinize(state, self.rng) if self.mode == "fair" else state
            for a, (n, w) in search(world, per, self.rng, self.c).items():
                n_tot[a] = n_tot.get(a, 0) + n
                w_tot[a] = w_tot.get(a, 0.0) + w
        seen = [a for a in legal if n_tot.get(a, 0) > 0] or legal
        score = (lambda a: n_tot.get(a, 0)) if self.agg == "visits" else (lambda a: w_tot.get(a, 0.0) / max(1, n_tot.get(a, 0)))
        best = max(score(a) for a in seen)
        return self.rng.choice([a for a in seen if score(a) == best])

    @property
    def cheat(self) -> bool:
        return self.mode != "fair"

    def name(self) -> str:
        return f"UCT({self.mode},K={self.K},n={self.sims},{self.agg})"
