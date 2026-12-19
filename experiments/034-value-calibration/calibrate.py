"""Exp 034: how well does the AlphaZero value head predict (a) its own training target and (b) the game result?
Plays self-play games with the same honest search as training (sampling from visit counts), records for every
decision: the network value for the mover, the targets, and how many out-of-play cards the network cannot see.
  python experiments/034-value-calibration/calibrate.py --ckpt <ckpt> --games 300 --sims 200 --k 2 --procs 2
"""
import argparse, json, os, sys, time, random
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import r7core
from evaluation.full_play import az_eval

LAM = 0.25


def play(args):
    seed, ckpt, sims, k = args
    ev = az_eval(ckpt)
    rng = random.Random(seed)
    g = r7core.FGame.new_game(seed)
    rows, rnd = [], 0
    s = r7core.FSearcher(sims=sims, k=k, c_puct=1.0, temp=1.0, noise=False, seed=seed)
    while not g.game_over:
        while not g.round_over:
            me = g.cur
            obs = np.asarray(g.obs(me))
            legal = g.legal()
            _, v = ev(obs, legal)
            top = g.canvas_top
            under = [c for c in g.canvas_cards() if c != top]
            unseen_out = len(under) + len(g.pile(0)) + len(g.pile(1))
            outmask = 0
            for c in under + list(g.pile(0)) + list(g.pile(1)): outmask |= 1 << int(c)
            rows.append(dict(obs=obs.astype(np.float16), outmask=outmask, mover=me, v=v, round=rnd, scores=list(g.scores), hand=len(g.hand(me)),
                             opp_hand=len(g.hand(1 - me)), deck=g.deck_size, out=unseen_out, n_legal=len(legal)))
            if len(legal) == 1:
                a = legal[0]
            else:
                o, lg = s.begin(g)
                while True:
                    pr, val = ev(np.asarray(o), lg)
                    nxt = s.answer(pr.astype(np.float32), float(val))
                    if nxt is None: break
                    o, lg = nxt
                idx, pol, _ = s.result()
                pol = np.asarray(pol, dtype=np.float64); pol /= pol.sum()
                a = int(idx[np.random.default_rng(rng.randrange(1 << 30)).choice(len(idx), p=pol)])
            g = g.step(a)
        for r in rows:
            if r["round"] == rnd: r["after"] = list(g.scores)
        rnd += 1
        if not g.game_over:
            g = g.next_round(rng.randrange(1 << 62))
    w = g.game_winner
    for r in rows:
        m = r["mover"]; a = r["after"]
        r["round_v"] = float(np.tanh((a[m] - a[1 - m]) / 20.0))
        r["game_v"] = 0.0 if w < 0 else (1.0 if w == m else -1.0)
        r["target"] = (1 - LAM) * r["round_v"] + LAM * r["game_v"]
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--sims", type=int, default=200); ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--procs", type=int, default=2); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from multiprocessing import Pool
    t = time.time(); n = 0
    obs_all, mask_all, npz = [], [], a.out.replace(".jsonl", ".npz")
    save = lambda: np.savez_compressed(npz, obs=np.array(obs_all), out=np.array(mask_all))
    with Pool(a.procs) as pool, open(a.out, "w") as f:
        for i, rows in enumerate(pool.imap_unordered(play, [(10_000 + i, a.ckpt, a.sims, a.k) for i in range(a.games)])):
            for r in rows:                       # row j of the .jsonl = row j of the .npz
                obs_all.append(r.pop("obs")); m = r.pop("outmask")
                mask_all.append(np.array([(m >> c) & 1 for c in range(49)], dtype=np.uint8))
                r["game"] = i; f.write(json.dumps(r) + "\n")
            n += len(rows)
            if (i + 1) % 20 == 0:
                f.flush(); save()
                print(f"{i + 1} games, {n} positions, {time.time() - t:.0f}s", flush=True)
    save()
