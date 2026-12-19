"""Exp 034, part 2: does knowing the out-of-play cards help predict the value target?
Two identical small networks, same positions, same training: A sees the network's 311-number input,
B sees it plus the 49 out-of-play cards (canvas under the top card + score piles). Split by game (80/20), 3 seeds.
"""
import json, sys, numpy as np, torch, torch.nn as nn
base = sys.argv[1]
rows = [json.loads(l) for l in open(base + ".jsonl")]
d = np.load(base + ".npz"); n = min(len(rows), len(d["obs"]))
rows = rows[:n]; obs = d["obs"][:n].astype(np.float32); out = d["out"][:n].astype(np.float32)
t = np.array([r["target"] for r in rows], np.float32); games = np.array([r["game"] for r in rows])
v_net = np.array([r["v"] for r in rows], np.float32)
endg = np.array([min(r["hand"], r["opp_hand"]) <= 1 for r in rows])
late = np.array([max(r["scores"]) >= 25 for r in rows])
print(f"positions {n}, games {len(set(games))}")

def fit(X, tr, te, seed):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1), nn.Tanh())
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-5)
    Xt, yt = torch.from_numpy(X[tr]), torch.from_numpy(t[tr])
    best, best_pred = 9, None
    va = tr[: len(tr) // 10]; trn = tr[len(tr) // 10:]          # early stopping on a slice of the training games
    for ep in range(60):
        perm = np.random.default_rng(seed + ep).permutation(trn)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = ((m(torch.from_numpy(X[b])).squeeze(1) - torch.from_numpy(t[b])) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            e = ((m(torch.from_numpy(X[va])).squeeze(1).numpy() - t[va]) ** 2).mean()
            if e < best: best, best_pred = e, m(torch.from_numpy(X[te])).squeeze(1).numpy()
    return best_pred

res = {"A": [], "B": []}
for seed in range(3):
    rng = np.random.default_rng(seed); g = np.array(sorted(set(games))); rng.shuffle(g)
    test_g = set(g[: len(g) // 5]); te = np.where(np.isin(games, list(test_g)))[0]
    tr = np.where(~np.isin(games, list(test_g)))[0]; tr = tr[np.random.default_rng(seed).permutation(len(tr))]
    pa = fit(obs, tr, te, seed); pb = fit(np.concatenate([obs, out], 1), tr, te, seed)
    res["A"].append((te, pa)); res["B"].append((te, pb))

def summary(name, mask_fn):
    ea, eb, en = [], [], []
    for (te, pa), (_, pb) in zip(res["A"], res["B"]):
        m = mask_fn(te)
        ea.append(((pa[m] - t[te][m]) ** 2).mean()); eb.append(((pb[m] - t[te][m]) ** 2).mean())
        en.append(((v_net[te][m] - t[te][m]) ** 2).mean())
    ea, eb, en = map(np.array, (ea, eb, en))
    print(f"  {name:38s} A (current input) {ea.mean():.4f}   B (+ out-of-play cards) {eb.mean():.4f}   "
          f"B better by {(1 - eb / ea).mean():+6.1%} (seeds {', '.join(f'{x:+.1%}' for x in 1 - eb / ea)})   "
          f"[our network: {en.mean():.4f}]")
print("held-out squared error vs the value target:")
summary("all positions", lambda te: np.ones(len(te), bool))
summary("late game (leader >= 25 points)", lambda te: late[te])
summary("endgame of a round (a hand <= 1 card)", lambda te: endg[te])
