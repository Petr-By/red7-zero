#!/usr/bin/env python3
"""Probe what a trained net has (not) learned, against a strong honest tree-search teacher.

  python scripts/probe_net.py <ckpt|initN> --games 40 --positions 1500 --teacher-sims 3200 --out experiments/010-probes/net.json

1. Positions: the net (honest AZ search, 200 sims, K=4) plays --games complete games against honest UCT
   (fair:200:5:value); every decision with more than one legal action is a candidate position.
2. Teacher: honest UCT with --teacher-sims split over K=10 sampled worlds; gives per-action mean value q(a)
   (random-rollout score difference, tanh(diff/20), from the mover's view). A second teacher run with another seed
   measures the teacher's own noise.
3. Candidates choose a move in each position: the net's raw policy (no search), the net with 200-sim honest search,
   honest UCT with 200 sims (the tree-search bot), the second teacher, a random move.
   Reported: top-1 agreement with the teacher's best action and mean regret = q_teacher(best) - q_teacher(chosen).
4. Value head: Spearman correlation of the net's value with the teacher's best q, and AUC of the net's value (and of the
   teacher's best q) for predicting the game winner; by phase (cards in the mover's hand).
"""
import argparse, json, math, os, random, sys, time
from multiprocessing import Pool
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import numpy as np
import torch

from game.actions import legal_actions
from game.engine import play_full_game
from evaluation.uct_bots import UCTBot, determinize, search as uct_search


def load_net(spec):
    from neural.network import net_from_state
    if spec.startswith("init"):
        from neural.network import Red7Net
        torch.manual_seed(int(spec[4:] or 0)); return Red7Net().eval()
    return net_from_state(torch.load(spec, map_location="cpu")["model_state"])


def teacher_q(state, sims, K, seed):
    """{action: mean value (mover view)} from honest UCT over K sampled worlds."""
    rng = random.Random(seed); n_tot, w_tot = {}, {}
    per = max(1, sims // K)
    for _ in range(K):
        for a, (n, w) in uct_search(determinize(state, rng), per, rng).items():
            n_tot[a] = n_tot.get(a, 0) + n; w_tot[a] = w_tot.get(a, 0.0) + w
    return {a: w_tot[a] / n_tot[a] for a in n_tot if n_tot[a] > 0}


def gen_positions(net, games, seed0, max_pos):
    from evaluation.az_bots import HonestAZBot
    out = []
    for i in range(games):
        bot = HonestAZBot(net, 200, 4, seed=seed0 + i)
        opp = UCTBot(sims=200, mode="fair", determinizations=5, agg="value", seed=seed0 + 1000 + i)
        first = i % 2 == 0
        r = play_full_game(bot if first else opp, opp if first else bot, seed=seed0 + i)
        for s, a in r["history"]:
            if len(legal_actions(s)) > 1 and not (s.round_over or s.game_over):
                out.append(dict(state=s, won=int(r["winner"] == s.current_player), seed=seed0 * 7919 + len(out)))
    random.Random(seed0).shuffle(out)
    return out[:max_pos]


_G = {}
def _init(spec, tsims):
    from neural.fast_net import FastNet
    net = load_net(spec); _G.update(net=net, fast=FastNet(net), tsims=tsims)


def _one(p):
    from neural.encoder import action_to_index, index_to_action
    from evaluation.az_bots import HonestAZBot
    s = p["state"]; legal = legal_actions(s); seed = p["seed"] * 10
    q1 = teacher_q(s, _G["tsims"], 10, seed + 1)
    q2 = teacher_q(s, _G["tsims"], 10, seed + 2)
    best = max(q1.values()); worst = min(q1.values())
    q_of = lambda a: q1.get(a, worst)
    idx = np.array([action_to_index(a) for a in legal])
    pri, val = _G["fast"].eval_batch([s], [idx])[0]
    moves = {
        "net_raw": legal[int(np.argmax(pri))],
        "net_search200": HonestAZBot(_G["net"], 200, 4, seed=seed + 3).choose_action(s, legal),
        "tree_search200": UCTBot(sims=200, mode="fair", determinizations=5, agg="value", seed=seed + 4).choose_action(s, legal),
        "teacher2": max(q2, key=q2.get),
        "random": random.Random(seed + 5).choice(legal),
    }
    top = {a for a, q in q1.items() if q == best}
    return dict(hand=len(s.hands[s.current_player]), won=p["won"], net_value=float(val), teacher_best=best,
                top1={k: int(m in top) for k, m in moves.items()}, regret={k: best - q_of(m) for k, m in moves.items()})


def auc(score, label):
    score, label = np.asarray(score), np.asarray(label)
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("net"); ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--positions", type=int, default=1500); ap.add_argument("--teacher-sims", type=int, default=3200)
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    a = ap.parse_args(); t0 = time.time()
    pos = gen_positions(load_net(a.net), a.games, a.seed * 100000, a.positions)
    print(f"{len(pos)} positions from {a.games} games ({time.time()-t0:.0f}s)", flush=True)
    with Pool(a.procs, initializer=_init, initargs=(a.net, a.teacher_sims)) as pool:
        recs = pool.map(_one, pos, chunksize=4)
    res = dict(net=a.net, positions=len(recs), games=a.games, teacher_sims=a.teacher_sims, seconds=round(time.time() - t0), by_phase={})
    phases = {"all": lambda r: True, "early (hand>=6)": lambda r: r["hand"] >= 6, "mid (hand 4-5)": lambda r: 4 <= r["hand"] <= 5, "late (hand<=3)": lambda r: r["hand"] <= 3}
    for name, f in phases.items():
        R = [r for r in recs if f(r)]
        if len(R) < 20: continue
        d = dict(n=len(R))
        for k in R[0]["top1"]:
            d[k] = dict(top1=float(np.mean([r["top1"][k] for r in R])), regret=float(np.mean([r["regret"][k] for r in R])))
        nv, tb, w = [r["net_value"] for r in R], [r["teacher_best"] for r in R], [r["won"] for r in R]
        d["value"] = dict(spearman_net_vs_teacher=spearman(nv, tb), auc_net_value_vs_winner=auc(nv, w), auc_teacher_value_vs_winner=auc(tb, w))
        res["by_phase"][name] = d
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(res, open(a.out, "w"), indent=2)
    lines = [f"positions {res['positions']} (from {a.games} games), teacher {a.teacher_sims} sims x K=10, {res['seconds']}s", "",
             "| phase | n | move source | top-1 agreement with teacher | mean regret |", "|---|---|---|---|---|"]
    for name, d in res["by_phase"].items():
        for k in ("net_raw", "net_search200", "tree_search200", "teacher2", "random"):
            lines.append(f"| {name} | {d['n']} | {k} | {100*d[k]['top1']:.0f}% | {d[k]['regret']:.3f} |")
    lines += ["", "| phase | Spearman(net value, teacher best q) | AUC net value -> winner | AUC teacher q -> winner |", "|---|---|---|---|"]
    for name, d in res["by_phase"].items():
        v = d["value"]; lines.append(f"| {name} | {v['spearman_net_vs_teacher']:.2f} | {v['auc_net_value_vs_winner']:.2f} | {v['auc_teacher_value_vs_winner']:.2f} |")
    open(os.path.splitext(a.out)[0] + ".md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
