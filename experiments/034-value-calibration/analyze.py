"""Exp 034 analysis: value-head error overall, by game stage, by hand sizes and by the number of out-of-play
cards the network cannot see; calibration of the value against the game result."""
import json, sys, numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
v = np.array([r["v"] for r in rows]); t = np.array([r["target"] for r in rows]); gv = np.array([r["game_v"] for r in rows])
rv = np.array([r["round_v"] for r in rows])
print(f"positions {len(rows)} from {len({r['game'] for r in rows})} games")
def boot(x, n=300, seed=0):
    rng = np.random.default_rng(seed); m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])
def report(name, mask):
    if mask.sum() < 30: return
    e = (v[mask] - t[mask]) ** 2; lo, hi = boot(e)
    bias = (v[mask] - t[mask]).mean()
    base = ((t[mask] - t[mask].mean()) ** 2).mean()          # error of always guessing the group mean
    print(f"  {name:32s} n={mask.sum():6d}  error {e.mean():.3f} [{lo:.3f},{hi:.3f}]  bias {bias:+.3f}  "
          f"(constant-guess error {base:.3f}, explained {1 - e.mean() / base:5.1%})")
print("\nsquared error of the value vs its training target (0.75 round + 0.25 game):")
report("all", np.ones(len(rows), bool))
out = np.array([r["out"] for r in rows])
print("by out-of-play cards the network cannot see (canvas under the top + score piles):")
for lo_, hi_ in [(0, 0), (1, 5), (6, 10), (11, 15), (16, 49)]:
    report(f"{lo_}-{hi_} unseen out", (out >= lo_) & (out <= hi_))
hand = np.array([r["hand"] for r in rows]); oh = np.array([r["opp_hand"] for r in rows])
print("by cards in hand (mover / opponent):")
for h in [(0, 1), (2, 3), (4, 5), (6, 9)]:
    report(f"mover hand {h[0]}-{h[1]}", (hand >= h[0]) & (hand <= h[1]))
for h in [(0, 1), (2, 3), (4, 9)]:
    report(f"opponent hand {h[0]}-{h[1]}", (oh >= h[0]) & (oh <= h[1]))
mx = np.array([max(r["scores"]) for r in rows])
print("by game stage (leader's score before this round):")
for lo_, hi_ in [(0, 9), (10, 19), (20, 29), (30, 39)]:
    report(f"leader {lo_}-{hi_}", (mx >= lo_) & (mx <= hi_))
print("\ncalibration vs the GAME result (value bin -> mover's actual win rate):")
for lo_, hi_ in [(-1, -.6), (-.6, -.3), (-.3, -.1), (-.1, .1), (.1, .3), (.3, .6), (.6, 1.01)]:
    m = (v >= lo_) & (v < hi_)
    if m.sum() >= 30:
        print(f"  value [{lo_:+.1f},{hi_:+.1f})  n={m.sum():6d}  mover wins game {(gv[m] > 0).mean():5.1%}   "
              f"mean target {t[m].mean():+.2f}  mean value {v[m].mean():+.2f}")
