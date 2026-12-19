#!/usr/bin/env python3
"""Belief test (exp 028): how much does the public history of a round reveal about the opponent's hidden hand?

  python scripts/belief_test.py gen  --policy <ppo ckpt> --games 6000 --out <dir>      # self-play positions
  python scripts/belief_test.py train --data <dir> --model {current,history} --out <dir>

At every decision of the player to move (the "observer") we store what the observer may know and the truth:
  obs       208 numbers, the agents' normal input (top canvas card only, no history)
  unseen    49-bit mask of cards the observer cannot see (not in own hand, either palette, the canvas played this
            round, or the score piles): the opponent's hand is a subset of it, the rest is the draw deck
  k         opponent hand size;  hand = the opponent's true hand (49-bit, the target)
  hist      the last 12 moves of this round, newest first, both players: who moved, move type, palette card,
            canvas card, the rule before the move, the mover's palette before the move (1,920 numbers)
Models predict, for every unseen card, the probability that the opponent holds it (49 sigmoid outputs, loss only on
unseen cards). Baseline = uniform guess k / |unseen|, which is exactly what the honest search samples from.
Metrics on held-out games: cross-entropy per unseen card (bits) vs the uniform guess, and "top-k hit rate": of the
k cards the model ranks highest, the share the opponent really holds (uniform expectation = k / |unseen|).
Games: both seats played by the PPO policy, moves sampled from it (realistic, slightly varied play).
"""
import argparse, json, math, os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NC, H, MOVE_DIM = 49, 12, 2 + 4 + 49 + 49 + 7 + 49     # 160 numbers per move


def bits(m):
    return np.array([(m >> c) & 1 for c in range(NC)], np.uint8)


def decode(a):
    if a == 0: return 0, -1, -1
    if a < 50: return 1, a - 1, -1
    if a < 99: return 2, -1, a - 50
    o = a - 99; return 3, o // 49, o % 49


def move_vec(actor_is_me, a, rule, pal_before):
    v = np.zeros(MOVE_DIM, np.uint8)
    v[0 if actor_is_me else 1] = 1
    t, pc, cc = decode(a)
    v[2 + t] = 1
    if pc >= 0: v[6 + pc] = 1
    if cc >= 0: v[55 + cc] = 1
    v[104 + rule] = 1
    v[111:160] = bits(pal_before)
    return v


def gen(a):
    from training.ppo import deal_round, masked_logits
    from evaluation.ppo_bot import load_ppo
    net = load_ppo(a.policy); torch.set_num_threads(2)
    rng = np.random.default_rng(a.seed)
    n = a.envs
    O, U, K, HAND, HIST, GAME, MOVE = [], [], [], [], [], [], []      # bits stored packed below to save memory
    states = [deal_round(rng) for _ in range(n)]
    hist = [[] for _ in range(n)]                       # list of (actor, action, rule, actor palette before)
    gid = list(range(n)); next_gid = n; games_done = 0; mv = [0] * n
    t0 = time.time()
    while games_done < a.games:
        obs = np.zeros((n, 208), np.float32); mask = np.zeros((n, 2500), bool)
        for i, s in enumerate(states):
            cur = s.parts()[7]; obs[i] = s.obs(cur); mask[i, s.legal()] = True
        with torch.no_grad():
            lo, _ = net(torch.from_numpy(obs))
            act = torch.distributions.Categorical(logits=masked_logits(lo, torch.from_numpy(mask))).sample().numpy()
        for i, s in enumerate(states):
            hands, pals, piles, top, cset, deck, active, cur, scores, rover, gover, gw = s.parts()
            opp = 1 - cur
            seen = hands[cur] | pals[0] | pals[1] | cset | piles[0] | piles[1]
            unseen = ((1 << NC) - 1) & ~seen
            assert hands[opp] & ~unseen == 0
            if mask[i].sum() > 1 and hands[opp]:          # skip forced moves and empty opponent hands
                O.append(obs[i].astype(np.float16))
                U.append(np.packbits(bits(unseen))); K.append(bin(hands[opp]).count("1")); HAND.append(np.packbits(bits(hands[opp])))
                h = np.zeros((H, MOVE_DIM), np.uint8)
                for r, (actor, aa, rule, pb) in enumerate(reversed(hist[i][-H:])):
                    h[r] = move_vec(actor == cur, aa, rule, pb)
                HIST.append(np.packbits(h.reshape(-1))); GAME.append(gid[i]); MOVE.append(len(hist[i]))
            aa = int(act[i])
            hist[i].append((cur, aa, top % 7, pals[cur]))
            ns = s.step(aa); p = ns.parts()
            if p[9]:
                hist[i] = []
                nr = None if p[10] else deal_round(rng, tuple(p[8]), tuple(p[2]))
                if nr is None:
                    games_done += 1; gid[i] = next_gid; next_gid += 1
                    nr = deal_round(rng)
                ns = nr
            states[i] = ns
    os.makedirs(a.out, exist_ok=True)
    unp = lambda L: np.unpackbits(np.stack(L), axis=1)[:, :NC]
    np.savez(os.path.join(a.out, "data.npz"), obs=np.stack(O), unseen=unp(U), k=np.array(K, np.int8),
             hand=unp(HAND), hist=np.stack(HIST), game=np.array(GAME), move=np.array(MOVE, np.int16))
    print(f"{len(O)} positions from {games_done} games in {time.time()-t0:.0f}s", flush=True)


class Net(nn.Module):
    def __init__(self, d, h=512, drop=0.0):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop),
                               nn.Linear(h, h), nn.ReLU(), nn.Linear(h, NC))

    def forward(self, x):
        return self.f(x)


def features(d, idx, model):
    parts = [torch.from_numpy(d["obs"][idx].astype(np.float32)), torch.from_numpy(d["unseen"][idx].astype(np.float32)),
             torch.from_numpy(d["k"][idx].astype(np.float32))[:, None] / 7.0]
    if model == "history":
        hb = d["hist"][idx]
        if hb.shape[1] != H * MOVE_DIM:                                   # stored packed (8 bits per byte)
            hb = np.unpackbits(hb, axis=1)[:, :H * MOVE_DIM]
        parts.append(torch.from_numpy(hb.astype(np.float32)))
    return torch.cat(parts, 1)


def metrics(logit, unseen, hand, k):
    """mean cross-entropy (bits) per unseen card, top-k hit rate; logits=None -> uniform k/|unseen|."""
    nu = unseen.sum(1)
    if logit is None:
        p = (k[:, None] / nu[:, None]).expand_as(unseen) * unseen
        score = torch.rand_like(unseen) * unseen                      # random ranking among unseen
    else:
        p = torch.sigmoid(logit); score = torch.where(unseen > 0, logit, torch.full_like(logit, -1e9))
    p = p.clamp(1e-6, 1 - 1e-6)
    ce = -(hand * torch.log2(p) + (1 - hand) * torch.log2(1 - p)) * unseen
    ce_card = (ce.sum(1) / nu).mean().item()
    hits = []
    order = score.argsort(1, descending=True)
    for r in range(len(k)):
        kk = int(k[r]); hits.append(hand[r, order[r, :kk]].sum().item() / kk)
    return ce_card, float(np.mean(hits))


def train(a):
    torch.manual_seed(0); torch.set_num_threads(2)
    d = dict(np.load(os.path.join(a.data, "data.npz")))
    games = np.unique(d["game"]); rng = np.random.default_rng(0)
    test_games = set(rng.choice(games, size=len(games) // 5, replace=False))
    te = np.array([g in test_games for g in d["game"]]); tr_idx = np.flatnonzero(~te); te_idx = np.flatnonzero(te)
    dim = features(d, tr_idx[:2], a.model).shape[1]
    net = Net(dim, drop=a.dropout); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    best, best_state = 1e9, None
    U = lambda idx: torch.from_numpy(d["unseen"][idx].astype(np.float32))
    Y = lambda idx: torch.from_numpy(d["hand"][idx].astype(np.float32))
    t0 = time.time(); log = []
    for ep in range(a.epochs):
        net.train(); perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), 1024):
            idx = np.sort(perm[s:s + 1024])
            lo = net(features(d, idx, a.model)); u = U(idx)
            loss = (F.binary_cross_entropy_with_logits(lo, Y(idx), reduction="none") * u).sum() / u.sum()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); ev = evaluate(net, d, te_idx[:40000], a.model)
        log.append(dict(epoch=ep + 1, **ev, seconds=round(time.time() - t0)))
        print(json.dumps(log[-1]), flush=True)
        if ev["ce_bits_model"] < best:                                  # keep the best epoch (early stopping)
            best, best_state = ev["ce_bits_model"], {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval()
    full = evaluate(net, d, te_idx, a.model, by_move=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(model=a.model, train_positions=len(tr_idx), test_positions=len(te_idx), log=log, final=full),
              open(os.path.join(a.out, f"result_{a.model}{a.tag}.json"), "w"), indent=1)
    print("FINAL", json.dumps(full), flush=True)


def evaluate(net, d, idx, model, by_move=False):
    out = {}
    with torch.no_grad():
        groups = {"all": idx}
        if by_move:
            mv = d["move"][idx]
            groups.update({"move 0-1": idx[mv <= 1], "move 2-5": idx[(mv >= 2) & (mv <= 5)], "move 6+": idx[mv >= 6]})
        for name, g in groups.items():
            lo = torch.cat([net(features(d, g[s:s + 4096], model)) for s in range(0, len(g), 4096)])
            u = torch.from_numpy(d["unseen"][g].astype(np.float32)); y = torch.from_numpy(d["hand"][g].astype(np.float32))
            k = torch.from_numpy(d["k"][g].astype(np.float32))
            ce_m, hit_m = metrics(lo, u, y, k); ce_u, hit_u = metrics(None, u, y, k)
            out[name] = dict(n=len(g), ce_bits_model=round(ce_m, 4), ce_bits_uniform=round(ce_u, 4),
                             ce_reduction=round(1 - ce_m / ce_u, 4), topk_hit_model=round(hit_m, 4),
                             topk_hit_uniform=round(hit_u, 4))
    return out if by_move else out["all"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gen", "train"])
    ap.add_argument("--policy"); ap.add_argument("--games", type=int, default=6000); ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True); ap.add_argument("--data")
    ap.add_argument("--model", default="history", choices=["current", "history"]); ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.0); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    gen(a) if a.cmd == "gen" else train(a)
