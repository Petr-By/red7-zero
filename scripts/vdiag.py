#!/usr/bin/env python3
"""Value-head diagnosis (exp 062): is the value head near the best possible prediction, or is the training recipe
the limit?

  python scripts/vdiag.py gen --ckpt <net> --games 20000 --sims 800 --k 2 --procs 9 --seed 0 --out <dir>
      self-play with the current search exactly as train.py --engine full does it -> <dir>/shard_XXXX.npz (resumable)
  python scripts/vdiag.py fit --data <dir> --init <ckpt|scratch> --target outcome|mixq [--mix 0.5] --epochs 10
      --lr 3e-4 --frac 1.0 --seed 0 [--hidden 256 --blocks 6] --out <dir>/fits/<name>
      value-only training on the training games (game id % 10 != 0); held-out MSE against the outcome target
  python scripts/vdiag.py evalnet --data <dir> --ckpts a.pt,b.pt [--out res.json]
  python scripts/vdiag.py twins --ckpt <net> --positions 1500 --twins 8 --sims 200 --k 2 --procs 9 --seed 0
      --out <dir>/twins.npz    positions from search-vs-search games, each continued T times on re-dealt hidden cards
  python scripts/vdiag.py twinreport --twins <file> --ckpts a.pt,b.pt [--out report.md]
  python scripts/vdiag.py fitstable --fits <dir>/fits --evalnet <evalnet.json> --ref <ckpt> --out fits.md

Targets are the self-play value targets (value mode mix, lambda 0.25): 0.75 * round_value + 0.25 * game result, with
round_value = tanh((mover's total score - opponent's) / 20) at the end of the position's round, or +-1 if that round
ended the game (r7core full.rs round_value, selfplay.rs finish_game).
"""
from __future__ import annotations
import argparse, glob, json, math, os, random, sys, time
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np

N_OBS, N_ACT = 458, 296
# train.py --engine full defaults (scripts/train.py argparse, training/rust_selfplay.run_games) and exp 051's recipe
SP = dict(temp_moves=30, value_mode="mix", value_lambda=0.25, batch=32, c_puct=1.0, alpha=0.3, eps=0.25, noise=True)
SHARD = 100            # games per shard


def _pool_map(fn, jobs, procs):
    if procs <= 1:
        for j in jobs: yield fn(j)
        return
    with Pool(procs) as pool:
        yield from pool.imap(fn, jobs)


# ------------------------------------------------------------------ values

def round_value(a, b, target=40):
    """r7core full.rs round_value without a round table: +-1 (0 tie) if a score reached the target, else tanh."""
    if a >= target or b >= target: return 1.0 if a > b else (-1.0 if b > a else 0.0)
    return math.tanh((a - b) / 20.0)


def mix_target(round_scores, pov, winner, lam=0.25):
    """selfplay.rs finish_game, value mode mix: (1 - lam) * round_value + lam * game result (mover's side)."""
    g = 0.0 if winner < 0 else (1.0 if winner == pov else -1.0)
    return (1 - lam) * round_value(round_scores[pov], round_scores[1 - pov]) + lam * g


def mixq_target(outcome, root_q, mix):
    return (1 - mix) * np.asarray(outcome) + mix * np.asarray(root_q)


# ------------------------------------------------------------------ gen

def _load_fast(ckpt):
    import torch
    from neural.network import net_from_state
    from neural.fast_net import FastNet
    return FastNet(net_from_state(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state"]))


def gen_shard(job):
    """One shard of self-play games with the current (PUCT) search, train.py's arguments."""
    ckpt, shard, gids, sims, k, seed, out = job
    for v in ("R7_GUMBEL", "R7_SCORE_BETA", "R7_Z_LAMBDA", "R7_Z_TAU"): os.environ.pop(v, None)
    from training.rust_selfplay import run_games
    fast = _load_fast(ckpt)
    t0 = time.time()
    games = run_games(fast, [seed * 1_000_003 + g for g in gids], sims, k, SP["temp_moves"], SP["value_mode"],
                      SP["value_lambda"], SP["batch"], SP["c_puct"], SP["alpha"], SP["eps"], SP["noise"], rules="full")
    cols = {c: [] for c in ("gid", "obs", "pov", "value", "result", "score", "root_q", "n_legal")}
    for gid, g in zip(gids, games):
        assert g["leaks"] == 0
        n = len(g["value"]); pov = np.asarray(g["pov"], dtype=np.int8); w = int(g["winner"])
        cols["gid"].append(np.full(n, gid, np.int32)); cols["obs"].append(np.asarray(g["obs"], np.float16))
        cols["pov"].append(pov); cols["value"].append(np.asarray(g["value"], np.float32))
        cols["result"].append(np.where(w < 0, 0.0, np.where(pov == w, 1.0, -1.0)).astype(np.float32))
        cols["score"].append(np.asarray(g["score"], np.float32)); cols["root_q"].append(np.asarray(g["root_q"], np.float32))
        cols["n_legal"].append(np.diff(np.asarray(g["legal_off"])).astype(np.int16))
    path = os.path.join(out, f"shard_{shard:04d}.npz")
    np.savez(path + ".tmp.npz", **{c: np.concatenate(v) for c, v in cols.items()})
    os.replace(path + ".tmp.npz", path)
    return shard, len(gids), sum(len(g["value"]) for g in games), time.time() - t0


def gen(a):
    os.makedirs(a.out, exist_ok=True)
    n_sh = (a.games + SHARD - 1) // SHARD
    def done(s, gids):                                   # a shard counts only if it holds exactly its games
        f = os.path.join(a.out, f"shard_{s:04d}.npz")
        return os.path.exists(f) and np.array_equal(np.unique(np.load(f)["gid"]), np.asarray(gids))
    jobs = [(a.ckpt, s, g, a.sims, a.k, a.seed, a.out) for s in range(n_sh)
            for g in [list(range(s * SHARD, min(a.games, (s + 1) * SHARD)))] if not done(s, g)]
    json.dump(dict(vars(a), selfplay=SP, shard_games=SHARD), open(os.path.join(a.out, "gen_config.json"), "w"), indent=1)
    print(f"{n_sh} shards of {SHARD} games, {n_sh - len(jobs)} done, {len(jobs)} to go; self-play {SP}", flush=True)
    t0 = time.time(); ng = npos = 0
    for s, g, p, sec in _pool_map(gen_shard, jobs, a.procs):
        ng += g; npos += p
        print(f"shard {s}: {g} games, {p} positions, {sec:.0f}s; total {ng} games, {npos} positions, "
              f"{ng / (time.time() - t0):.2f} games/s", flush=True)


def load_data(d):
    fs = sorted(glob.glob(os.path.join(d, "shard_*.npz")))
    if not fs: raise SystemExit(f"no shards in {d}")
    parts = [dict(np.load(f)) for f in fs]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def split(gid, frac=1.0, seed=0):
    """Whole games: game id % 10 == 0 held out; --frac of the other games (chosen by game) for training."""
    held = gid % 10 == 0
    games = np.unique(gid[~held])
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(games, size=max(1, int(round(frac * len(games)))), replace=False).tolist()) if frac < 1 else None
    train = ~held if keep is None else (~held & np.isin(gid, list(keep)))
    return train, held


# ------------------------------------------------------------------ networks

def device():
    import torch
    return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"


def load_net(path):
    import torch
    from neural.network import net_from_state
    return net_from_state(torch.load(path, map_location="cpu", weights_only=False)["model_state"])


def init_net(init, hidden, blocks):
    """As train.py --engine full: Red7Net(458 inputs, 296 moves); --init copies a checkpoint's weights, zero weights
    for inputs it lacks (311 -> 409 -> 458). Copied from scripts/train.py main() (inline there, not importable)."""
    import torch
    from neural.network import Red7Net
    if init and init != "scratch":
        src = torch.load(init, map_location="cpu", weights_only=False)["model_state"]
        hidden = src["input_block.0.weight"].shape[0]
        blocks = 1 + max(int(k.split(".")[1]) for k in src if k.startswith("res_blocks."))
        net = Red7Net(obs_size=N_OBS, action_size=N_ACT, hidden=hidden, num_blocks=blocks, score=False)
        dst = net.state_dict()
        for k, w in src.items():
            if k == "input_block.0.weight" and w.shape[1] < dst[k].shape[1]:
                pad = torch.zeros(dst[k].shape[0], dst[k].shape[1] - w.shape[1], dtype=w.dtype)
                w = torch.cat([w, pad], 1)
            dst[k] = w
        net.load_state_dict(dst)
        return net
    return Red7Net(obs_size=N_OBS, action_size=N_ACT, hidden=hidden, num_blocks=blocks, score=False)


def predict(net, obs, dev="cpu", bs=8192):
    import torch
    net = net.to(dev).eval(); n_in = net.input_block[0].in_features
    out = []
    with torch.no_grad():
        for i in range(0, len(obs), bs):
            x = torch.as_tensor(np.asarray(obs[i:i + bs, :n_in], np.float32), device=dev)
            out.append(net(x)[1].squeeze(-1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def heldout_stats(pred, y):
    pred, y = np.asarray(pred, np.float64), np.asarray(y, np.float64)
    mse = float(np.mean((pred - y) ** 2)); var = float(np.var(y))
    return dict(mse=mse, bias=float(np.mean(pred - y)), const_mse=var, explained=1 - mse / var if var > 0 else 0.0, n=len(y))


# ------------------------------------------------------------------ fit

def fit(a):
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    D = load_data(a.data)
    tr, ho = split(D["gid"], a.frac, a.seed)
    y_out = D["value"]
    y = y_out if a.target == "outcome" else mixq_target(y_out, D["root_q"], a.mix).astype(np.float32)
    dev = device()
    net = init_net(a.init, a.hidden, a.blocks).to(dev)
    for p in net.policy_head.parameters(): p.requires_grad_(False)        # value only: the policy head is untouched
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr, weight_decay=1e-4)          # as train.py
    idx = np.flatnonzero(tr); hidx = np.flatnonzero(ho)
    steps = a.epochs * max(1, len(idx) // a.batch); step = 0
    os.makedirs(a.out, exist_ok=True)
    hist = []
    base = heldout_stats(np.full(len(hidx), np.mean(y_out[idx])), y_out[hidx])
    print(f"{len(idx)} train positions ({len(np.unique(D['gid'][idx]))} games), {len(hidx)} held out "
          f"({len(np.unique(D['gid'][hidx]))} games); constant predictor held-out MSE {base['const_mse']:.4f}; "
          f"device {dev}", flush=True)
    rng = np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        net.train(); t0 = time.time(); perm = rng.permutation(idx); ls = []
        for i in range(0, len(perm) - a.batch + 1 if len(perm) >= a.batch else 1, a.batch):
            b = np.sort(perm[i:i + a.batch])
            lr = 0.5 * a.lr * (1 + math.cos(math.pi * min(step, steps) / steps))     # cosine decay to 0
            for g in opt.param_groups: g["lr"] = lr
            x = torch.as_tensor(D["obs"][b].astype(np.float32), device=dev)
            t = torch.as_tensor(y[b], device=dev)
            v = net(x)[1].squeeze(-1)
            loss = torch.mean((v - t) ** 2)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            ls.append(loss.item())
        sec = time.time() - t0
        h = heldout_stats(predict(net, D["obs"][hidx], dev), y_out[hidx])
        rec = dict(epoch=ep + 1, train_loss=float(np.mean(ls)), heldout_mse=h["mse"], heldout_bias=h["bias"],
                   heldout_explained=h["explained"], const_mse=h["const_mse"], seconds=round(sec, 1),
                   sec_per_100k=round(sec / max(len(idx), 1) * 1e5, 2))
        hist.append(rec)
        print(f"epoch {ep + 1}: train loss {rec['train_loss']:.4f}  held-out MSE (outcome) {h['mse']:.4f} "
              f"(constant {h['const_mse']:.4f}, explained {h['explained']:.3f})  {sec:.0f}s", flush=True)
    import torch as _t
    net = net.cpu().eval()
    _t.save({"model_state": net.state_dict(), "iter": 0}, os.path.join(a.out, "final.pt"))
    json.dump(dict(args=vars(a), train_positions=int(len(idx)), heldout_positions=int(len(hidx)), epochs=hist,
                   final=hist[-1] if hist else None), open(os.path.join(a.out, "metrics.json"), "w"), indent=1)


def evalnet(a):
    D = load_data(a.data)
    _, ho = split(D["gid"])
    hidx = np.flatnonzero(ho)
    res = {}
    for c in [x for x in a.ckpts.split(",") if x]:
        h = heldout_stats(predict(load_net(c), D["obs"][hidx], device()), D["value"][hidx]); res[c] = h
        print(f"{c}: held-out MSE {h['mse']:.4f}  bias {h['bias']:+.4f}  explained variance {h['explained']:.3f}  "
              f"(constant {h['const_mse']:.4f}, {h['n']} positions)", flush=True)
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


def fitstable(a):
    ev = json.load(open(a.evalnet)); ref = ev[a.ref]["mse"]
    L = [f"# Value-only fits (held-out MSE against the outcome target; reference {a.ref}: {ref:.4f})\n",
         "| fit | target | init | train games | epochs | train loss | held-out MSE | change vs reference |",
         "|---|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(os.path.join(a.fits, "*", "metrics.json"))):
        m = json.load(open(f)); fin = m["final"]; ar = m["args"]
        if not fin: continue
        tgt = ar["target"] + (f" {ar['mix']}" if ar["target"] == "mixq" else "")
        L.append(f"| {os.path.basename(os.path.dirname(f))} | {tgt} | {os.path.basename(str(ar['init']))} | "
                 f"{ar['frac']:g} | {fin['epoch']} | {fin['train_loss']:.4f} | {fin['heldout_mse']:.4f} | "
                 f"{100 * (fin['heldout_mse'] / ref - 1):+.1f}% |")
    txt = "\n".join(L) + "\n"; print(txt)
    if a.out: open(a.out, "w").write(txt)


# ------------------------------------------------------------------ twins

def play_rest(w, spec, seed):
    """Play state w to the end of the game with spec on both sides. Returns (scores at the end of w's round,
    winner)."""
    from evaluation.full_play import make_fbot
    bots = (make_fbot(spec, seed=2 * seed + 1), make_fbot(spec, seed=2 * seed + 2))
    rng = random.Random(seed); rs = None
    while not w.game_over:
        while not w.round_over:
            w = w.step(bots[w.cur].act(w))
        if rs is None: rs = tuple(int(x) for x in w.scores)
        if not w.game_over: w = w.next_round(rng.randrange(1 << 62))
    if rs is None: rs = tuple(int(x) for x in w.scores)
    return rs, int(w.game_winner)


def twin_game(job):
    """One search-vs-search game; up to 4 sampled decisions (>= 2 legal moves), each continued T times."""
    gi, spec, gseed, T, per_game, part = job
    if part and os.path.exists(part):
        z = np.load(part); return gi, z["obs"], z["targets"]
    import r7core
    from evaluation.full_play import make_fbot, cache_nets
    cache_nets()
    bots = (make_fbot(spec, seed=2 * gseed + 1), make_fbot(spec, seed=2 * gseed + 2))
    rng = random.Random(gseed)
    s = r7core.FGame.new_game(gseed); dec = []
    while not s.game_over:
        while not s.round_over:
            if len(s.legal()) >= 2: dec.append(s)
            s = s.step(bots[s.cur].act(s))
        if not s.game_over: s = s.next_round(rng.randrange(1 << 62))
    pick = sorted(rng.sample(range(len(dec)), min(per_game, len(dec))))
    obs, tg = [], []
    for j, i in enumerate(pick):
        st = dec[i]; p = st.cur
        obs.append(np.asarray(st.obs(p), np.float16))
        row = []
        for t in range(T):
            sd = gseed * 1000 + j * 50 + t
            rs, w = play_rest(st.determinize(sd), spec, sd)
            row.append(mix_target(rs, p, w))
        tg.append(row)
    obs = np.asarray(obs, np.float16).reshape(-1, N_OBS); tg = np.asarray(tg, np.float32).reshape(-1, T)
    if part: np.savez(part, obs=obs, targets=tg)
    return gi, obs, tg


def twins(a):
    spec = f"az-search:{a.ckpt}:{a.sims}:{a.k}"
    pdir = a.out + ".parts"; os.makedirs(pdir, exist_ok=True)
    O, Tg, G = [], [], []
    t0 = time.time(); n = 0; gi = 0
    while n < a.positions:
        batch = range(gi, gi + max(a.procs * 2, 1))
        jobs = [(g, spec, a.seed * 1_000_003 + g, a.twins, 4, os.path.join(pdir, f"game_{g:05d}.npz")) for g in batch]
        for g, o, t in _pool_map(twin_game, jobs, a.procs):      # in game order: deterministic
            if n >= a.positions: break
            o, t = o[:a.positions - n], t[:a.positions - n]
            O.append(o); Tg.append(t); G.append(np.full(len(o), g, np.int32)); n += len(o)
        gi += len(batch)
        print(f"{n} positions from {gi} games, {time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, obs=np.concatenate(O), targets=np.concatenate(Tg), gid=np.concatenate(G), spec=spec)
    print(f"{n} positions x {a.twins} twins -> {a.out}  ({time.time() - t0:.0f}s)", flush=True)


def twin_stats(targets, preds=None):
    """targets (N, T). m = per-position mean (low-noise truth), s2 = mean within-position variance."""
    Y = np.asarray(targets, np.float64); N, T = Y.shape
    m = Y.mean(1); s2 = float(Y.var(1, ddof=1).mean())
    pv = float(np.var(m) - s2 / T)
    out = dict(n=N, twins=T, total_var=float(np.var(Y)), predictable=pv, unpredictable=s2)
    if preds is not None:
        p = np.asarray(preds, np.float64)
        mse = float(np.mean((p - m) ** 2))
        out.update(mse=mse, bias=float(np.mean(p - m)), corr=float(np.corrcoef(p, m)[0, 1]) if p.std() > 0 else float("nan"),
                   share=1 - (mse - s2 / T) / pv if pv > 0 else float("nan"))
    return out


def twinreport(a):
    z = np.load(a.twins)
    base = twin_stats(z["targets"])
    L = [f"# Twin study: {base['n']} positions x {base['twins']} continuations ({z['spec']})\n",
         f"- variance of single targets: {base['total_var']:.4f}",
         f"- predictable share (variance of the twin mean, corrected for its noise): {base['predictable']:.4f} "
         f"({base['predictable'] / base['total_var']:.1%})",
         f"- unpredictable share (mean within-position variance): {base['unpredictable']:.4f} "
         f"({base['unpredictable'] / base['total_var']:.1%})\n",
         "| checkpoint | MSE vs twin mean | bias | correlation | share of the predictable variance explained |",
         "|---|---|---|---|---|"]
    for c in [x for x in a.ckpts.split(",") if x]:
        r = twin_stats(z["targets"], predict(load_net(c), z["obs"], device()))
        L.append(f"| {c} | {r['mse']:.4f} | {r['bias']:+.4f} | {r['corr']:.3f} | {r['share']:.3f} |")
    txt = "\n".join(L) + "\n"; print(txt)
    if a.out: open(a.out, "w").write(txt)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("--ckpt", required=True); g.add_argument("--games", type=int, default=20000)
    g.add_argument("--sims", type=int, default=800); g.add_argument("--k", type=int, default=2)
    g.add_argument("--procs", type=int, default=9); g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", required=True)
    f = sub.add_parser("fit"); f.add_argument("--data", required=True); f.add_argument("--init", default="scratch")
    f.add_argument("--hidden", type=int, default=256); f.add_argument("--blocks", type=int, default=6)
    f.add_argument("--target", choices=["outcome", "mixq"], default="outcome"); f.add_argument("--mix", type=float, default=0.5)
    f.add_argument("--epochs", type=int, default=10); f.add_argument("--lr", type=float, default=3e-4)
    f.add_argument("--frac", type=float, default=1.0); f.add_argument("--seed", type=int, default=0)
    f.add_argument("--batch", type=int, default=1024); f.add_argument("--out", required=True)
    e = sub.add_parser("evalnet"); e.add_argument("--data", required=True); e.add_argument("--ckpts", required=True)
    e.add_argument("--out")
    t = sub.add_parser("twins"); t.add_argument("--ckpt", required=True); t.add_argument("--positions", type=int, default=1500)
    t.add_argument("--twins", type=int, default=8); t.add_argument("--sims", type=int, default=200)
    t.add_argument("--k", type=int, default=2); t.add_argument("--procs", type=int, default=9)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--out", required=True)
    r = sub.add_parser("twinreport"); r.add_argument("--twins", required=True); r.add_argument("--ckpts", required=True)
    r.add_argument("--out")
    s = sub.add_parser("fitstable"); s.add_argument("--fits", required=True); s.add_argument("--evalnet", required=True)
    s.add_argument("--ref", required=True); s.add_argument("--out")
    a = ap.parse_args()
    dict(gen=gen, fit=fit, evalnet=evalnet, twins=twins, twinreport=twinreport, fitstable=fitstable)[a.cmd](a)


if __name__ == "__main__":
    main()
