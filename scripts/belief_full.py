#!/usr/bin/env python3
"""Belief test on the FULL rules (exp 045; exp 028 did the old rules): how much does the public history of a round
reveal about the opponent's hidden hand when our network plays both sides?

  python scripts/belief_full.py gen   --ckpt <net> --games 3000 --out <dir> [--sample 0.15] [--seed 0]
  python scripts/belief_full.py train --data <dir> --model {current,history} --out <dir>

At every decision of the player to move (the observer) with more than one legal move:
  obs     458 numbers, the network's input from the observer's side (current position only)
  unseen  49-bit mask of cards the observer cannot place: not in own hand, either palette, the canvas of this round,
          the score piles, the known deck top, or the opponent's KNOWN hand cards (those are excluded: certain)
  k       number of the opponent's hand cards that are not known;  hand = those cards (the target)
  hist    the last 12 moves of this round, newest first, both players: who moved, move type (8), card (49), the rule
          before the move (7), the mover's palette before the move (49)
Models predict for every unseen card the probability the opponent holds it; baseline = uniform k / |unseen|, which is
exactly what the honest search samples. Metric on held-out games: cross-entropy per unseen card (bits) and the top-k
hit rate. Moves: the network's most likely move, a sampled move with probability --sample (some variety).
"""
import argparse, os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import numpy as np

NC, H = 49, 12
MOVE_DIM = 2 + 8 + NC + 7 + NC


def decode(a):
    """full-rules action -> (type 0..7, card or -1): pass, palette, canvas, end, 7->canvas, 7->deck, 5 extra, 1 take."""
    if a == 0: return 0, -1
    if a < 50: return 1, a - 1
    if a < 99: return 2, a - 50
    if a == 99: return 3, -1
    if a < 149: return 4, a - 100
    if a < 198: return 5, a - 149
    if a < 247: return 6, a - 198
    return 7, a - 247


def mask(cards):
    m = np.zeros(NC, np.uint8)
    for c in cards: m[c] = 1
    return m


def gen(a):
    import random
    import r7core
    from evaluation.full_play import az_eval
    ev = az_eval(a.ckpt); rng = random.Random(a.seed)
    O, U, K, HAND, HIST, GAME = [], [], [], [], [], []
    t0 = time.time()
    for gi in range(a.games):
        s = r7core.FGame.new_game(a.seed * 1_000_000 + gi); hist = []
        while not s.game_over:
            if s.round_over:
                s = s.next_round(rng.randrange(1 << 62)); hist = []; continue
            lg = s.legal(); me = s.cur; opp = 1 - me
            if len(lg) > 1:
                oh = set(s.hand(opp)); kn = set(s.known_hand(opp))
                seen = set(s.hand(me)) | set(s.palette(0)) | set(s.palette(1)) | set(s.canvas_cards()) | set(s.pile(0)) \
                    | set(s.pile(1)) | set(s.known_top()) | kn
                unseen = [c for c in range(NC) if c not in seen]
                target = oh - kn
                if target:
                    O.append(np.asarray(s.obs(me), np.float16)); U.append(np.packbits(mask(unseen)))
                    K.append(len(target)); HAND.append(np.packbits(mask(target))); GAME.append(gi)
                    h = np.zeros((H, MOVE_DIM), np.uint8)
                    for r, (actor, aa, rule, pb) in enumerate(reversed(hist[-H:])):
                        t, c = decode(aa)
                        h[r, 0 if actor == me else 1] = 1; h[r, 2 + t] = 1
                        if c >= 0: h[r, 10 + c] = 1
                        h[r, 59 + rule] = 1; h[r, 66:66 + NC] = mask(pb)
                    HIST.append(np.packbits(h.reshape(-1)))
            if len(lg) == 1:
                act = int(lg[0])
            else:
                p, _ = ev(np.asarray(s.obs(me)), lg)
                act = int(lg[rng.choices(range(len(lg)), weights=p)[0]]) if rng.random() < a.sample else int(lg[int(np.argmax(p))])
            hist.append((me, act, s.rule, s.palette(me)))
            s = s.step(act)
        if (gi + 1) % 200 == 0: print(f"{gi + 1} games, {len(O)} positions, {time.time() - t0:.0f}s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    unp = lambda L: np.unpackbits(np.stack(L), axis=1)[:, :NC]
    np.savez(os.path.join(a.out, "data.npz"), obs=np.stack(O), unseen=unp(U), k=np.array(K, np.int8), hand=unp(HAND),
             hist=np.stack(HIST), game=np.array(GAME))
    print(f"{len(O)} positions from {a.games} games in {time.time() - t0:.0f}s", flush=True)


def train(a):
    import json
    import torch
    import torch.nn as nn
    torch.manual_seed(0); torch.set_num_threads(2)
    d = dict(np.load(os.path.join(a.data, "data.npz")))
    games = np.unique(d["game"]); rng = np.random.default_rng(0); rng.shuffle(games)
    test_g = set(games[: len(games) // 5])
    te = np.array([g in test_g for g in d["game"]]); tr = ~te

    def feats(idx):
        parts = [d["obs"][idx].astype(np.float32), d["unseen"][idx].astype(np.float32), d["k"][idx, None].astype(np.float32) / 7]
        if a.model == "history":
            parts.append(np.unpackbits(d["hist"][idx], axis=1)[:, :H * MOVE_DIM].astype(np.float32))
        return torch.from_numpy(np.concatenate(parts, 1))
    tri, tei = np.flatnonzero(tr), np.flatnonzero(te)
    dim = feats(tri[:2]).shape[1]
    net = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, NC))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    U = torch.from_numpy(d["unseen"].astype(np.float32)); Y = torch.from_numpy(d["hand"].astype(np.float32))
    Kt = torch.from_numpy(d["k"].astype(np.float32))

    def evaluate(idx, logits=None):
        u, y, k = U[idx], Y[idx], Kt[idx]; nu = u.sum(1)
        if logits is None:
            p = (k / nu)[:, None].expand_as(u) * u; score = torch.rand_like(u) * u
        else:
            p = torch.sigmoid(logits); score = torch.where(u > 0, logits, torch.full_like(logits, -1e9))
        p = p.clamp(1e-6, 1 - 1e-6)
        ce = (-(y * torch.log2(p) + (1 - y) * torch.log2(1 - p)) * u).sum(1) / nu
        order = score.argsort(1, descending=True)
        hits = [y[r, order[r, :int(k[r])]].sum().item() / int(k[r]) for r in range(len(idx))]
        return float(ce.mean()), float(np.mean(hits))
    best = None
    for ep in range(a.epochs):
        rng.shuffle(tri); net.train()
        for b in range(0, len(tri), 512):
            idx = tri[b:b + 512]
            lo = net(feats(idx)); u = U[idx]
            loss = (nn.functional.binary_cross_entropy_with_logits(lo, Y[idx], reduction="none") * u).sum() / u.sum()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            lo = torch.cat([net(feats(tei[b:b + 4096])) for b in range(0, len(tei), 4096)])
        ce, hit = evaluate(tei, lo)
        print(f"epoch {ep + 1}: test CE {ce:.4f} bits/card, top-k hit {hit:.4f}", flush=True)
        if best is None or ce < best[0]: best = (ce, hit, ep + 1)
    ce0, hit0 = evaluate(tei)
    res = dict(model=a.model, positions=int(len(d["k"])), test_positions=int(len(tei)), uniform_ce=ce0, uniform_hit=hit0,
               best_ce=best[0], best_hit=best[1], best_epoch=best[2], ce_gain_pct=100 * (ce0 - best[0]) / ce0)
    print(json.dumps(res), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"result_{a.model}.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("--ckpt", required=True); g.add_argument("--games", type=int, default=3000)
    g.add_argument("--out", required=True); g.add_argument("--sample", type=float, default=0.15); g.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--model", default="history")
    t.add_argument("--out", required=True); t.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    gen(a) if a.cmd == "gen" else train(a)
