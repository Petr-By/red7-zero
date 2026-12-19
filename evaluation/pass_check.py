"""Late-round pass check (exp 040, L-057): the honest search is optimistic about playing on late in a round (in each
deal both hands are visible to its tree), while passing is valued exactly. So near the end of a round, when the
search's best move is not clearly better than passing, test the top moves with honest playouts: deal the hidden cards
again from the mover's view, play the rest of the ROUND with the honest bot on both sides (every decision searched
from that player's own view), and compare the average end-of-round value with the exact value of passing.

Values are on the search's scale, from the mover's side: +-1 if the game ends, else tanh(score difference / 20).
"""
from __future__ import annotations
import math
import numpy as np
import r7core

PASS = 0


def value_for(g, me):
    """Search terminal value of a finished round/game from player `me`'s side."""
    if g.game_over:
        return 0.0 if g.game_winner < 0 else (1.0 if g.game_winner == me else -1.0)
    s = g.scores
    return math.tanh((s[me] - s[1 - me]) / 20.0)


def _search(g, evalf, sims, k, seed):
    s = r7core.FSearcher(sims=sims, k=k, c_puct=1.0, temp=1.0, noise=False, seed=seed)
    obs, lg = s.begin(g)
    while True:
        pr, val = evalf(np.asarray(obs), lg)
        nxt = s.answer(pr.astype(np.float32), float(val))
        if nxt is None: break
        obs, lg = nxt
    idx, pol, _ = s.result()
    return int(idx[int(np.argmax(pol))])


def playout(g, a, evalf, sims, k, seed):
    """Play move a, then the rest of the round with the honest search on both sides; value for the mover of g."""
    me = g.cur
    g = g.step(a); n = 0
    while not (g.round_over or g.game_over):
        lg = g.legal()
        g = g.step(int(lg[0]) if len(lg) == 1 else _search(g, evalf, sims, k, seed * 7919 + n)); n += 1
    return value_for(g, me)


def should_check(g, best_value, hand_max=4, gap=0.25):
    """Run the check only late in the round (mover has <= hand_max cards), when passing is legal, in the main step,
    and the search's best move is not clearly better than passing (by less than `gap` on the value scale)."""
    if g.phase != 0 or PASS not in list(g.legal()) or len(g.hand(g.cur)) > hand_max: return False
    pv = value_for(g.step(PASS), g.cur)
    return best_value is None or best_value - pv < gap


def pass_check(g, cands, evalf, deals=32, sims=100, k=2, seed=0, margin=0.02):
    """cands: up to 2 non-pass moves (best first). Returns dict(pass_value, moves=[(a, mean, se)], recommend_pass).
    Each deal is an honest re-deal of the hidden cards from the mover's view (FGame.determinize); every candidate is
    played out on the same deals. Pass is recommended when its exact value beats every candidate's mean by more than
    max(margin, 1.5 standard errors)."""
    me = g.cur
    pv = value_for(g.step(PASS), me)
    res = []
    worlds = [g.determinize(seed * 1000003 + d) for d in range(deals)]
    for a in cands:
        vals = [playout(w, a, evalf, sims, k, seed + d) for d, w in enumerate(worlds)]
        res.append((int(a), float(np.mean(vals)), float(np.std(vals) / math.sqrt(len(vals)))))
    rec = bool(res) and all(pv > m + max(margin, 1.5 * se) for _, m, se in res)
    return dict(pass_value=round(pv, 3), moves=[(a, round(m, 3), round(se, 3)) for a, m, se in res],
                recommend_pass=rec)
