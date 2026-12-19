#!/usr/bin/env python3
"""Exploiter with search (exp 075 stage 2): a learner L (AlphaZero net + search) trained only on its own decisions in
games against a FROZEN engine F (arm A), or the identical pipeline in self-play (arm B, --frozen ""), so the two arms
differ only in the opponent.

  python scripts/train_vs_frozen.py --init <C/400> --frozen <C/400> --out <dir> [--max-seconds 43200]   # arm A
  python scripts/train_vs_frozen.py --init <C/400> --frozen "" --out <dir>                              # arm B

Self-play part: a Python copy of the Rust self-play (r7core selfplay.rs GameRun / training/rust_selfplay.py) driven
through the step-wise r7core.FSearcher API, many games in lockstep per process with one batched network call per step:
- learner decisions: the PUCT search exp 051 C trained with (800 sims, 2 deals, c_puct 1, root Dirichlet noise alpha
  0.3 eps 0.25, honest re-deals, exact mode), temperature 1 for the first 30 decisions of the game (both players'
  decisions count, as GameRun.move_count), then 0; the move is sampled from the search policy (temperature 0: the
  policy is one-hot on the most visited move); stored: obs(mover), the search policy (= the policy target), mask, and
  at the end of the game the value target 0.75 * round value + 0.25 * game result (value mode mix, lambda 0.25;
  round value = tanh(total score difference / 20) after the position's round, +-1 if that round ended the game).
- frozen decisions (arm A): exactly the play-time bot azgz-search:<frozen>:<sims>:<K>:<lambda> (evaluation/full_play
  NetF: noise-aware Gumbel root, no noise, no temperature, one FSearcher per game seeded per game, no search when only
  one move is legal), the network evaluated one position at a time as az_eval does.
Training part: scripts/train.py's recipe, unchanged classes: CompactReplay (100,000 positions), Trainer (loss, Adam
lr 3e-4 weight decay 1e-4, batch 256, gradient clipping), 200 games then 200 gradient steps per iteration.
Writes config.json, metrics.jsonl, ckpt_iterNNN.pt ({"model_state", "iter"}, loadable by the az: bot specs),
state.pt + buffer.pkl (resume: rerun the same command), STOP file / --max-seconds stop after an iteration.
"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from multiprocessing import Pool
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import torch

N_ACT = 296


def round_value(a, b, target=40):
    """r7core full.rs round_value without a round table."""
    if a >= target or b >= target: return 1.0 if a > b else (-1.0 if b > a else 0.0)
    return float(np.tanh((a - b) / 20.0))


def value_target(round_scores, rnd, pov, winner, lam=0.25):
    """selfplay.rs finish_game, value mode mix."""
    g = 0.0 if winner < 0 else (1.0 if winner == pov else -1.0)
    sc = round_scores[rnd]
    return (1 - lam) * round_value(sc[pov], sc[1 - pov]) + lam * g


_FROZEN = {}


def frozen_eval(path):
    if path not in _FROZEN:
        from evaluation.full_play import az_eval
        _FROZEN[path] = az_eval(path)
    return _FROZEN[path]


def play_games(job):
    """Play games in lockstep. Returns (games, stats); a game = list of (obs, policy, value, mask) of stored decisions."""
    state, frozen, seeds, cfg = job
    import r7core
    from neural.network import net_from_state
    from neural.fast_net import FastNet
    from training.rust_selfplay import eval_obs
    torch.set_num_threads(1)
    fast = FastNet(net_from_state(state))
    fev = frozen_eval(frozen) if frozen else None
    ffast = FastNet(net_from_state(torch.load(frozen, map_location="cpu", weights_only=False)["model_state"])) \
        if frozen and cfg.get("frozen_batched") else None
    G = []
    for gs in seeds:
        rng = random.Random(gs)
        G.append(dict(seed=gs, g=r7core.FGame.new_game(gs), rng=rng, act=random.Random(gs ^ 0x9E3779B97F4A7C15),
                      moves=0, hist=[], rounds=[], lseat=gs % 2, s=None, who=None, req=None, done=False,
                      fs=r7core.FSearcher(sims=cfg["fsims"], k=cfg["fk"], c_puct=1.0, temp=0.0, noise=False,
                                          seed=2 * gs + 2, gumbel=True, z_lambda=cfg["flam"]) if frozen else None))
    out, stats = [], dict(games=0, learner_wins=0, decisions=0, stored=0)

    def start(x):
        """Advance game x to its next search request (or its end)."""
        while True:
            g = x["g"]
            if g.round_over:
                x["rounds"].append([int(v) for v in g.scores])
                if g.game_over: return finish(x)
                g = x["g"] = g.next_round(x["rng"].randrange(1 << 62))
                if g.game_over: return finish(x)
                continue
            learner = not frozen or g.cur == x["lseat"]
            if learner:
                tau = 1.0 if x["moves"] < cfg["temp_moves"] else 0.0
                s = r7core.FSearcher(sims=cfg["sims"], k=cfg["k"], c_puct=1.0, alpha=0.3, eps=0.25, temp=tau, noise=True,
                                     seed=x["rng"].getrandbits(63))
            else:
                lg = g.legal()
                if len(lg) == 1:                                   # NetF.act: no search with one legal move
                    if cfg.get("trace") is not None: cfg["trace"].append((x["seed"], g, int(lg[0])))
                    x["g"] = g.step(int(lg[0])); x["moves"] += 1; continue
                s = x["fs"]
            x["s"], x["who"] = s, "L" if learner else "F"
            x["req"] = s.begin(g)
            return

    def finish(x):
        w = int(x["g"].game_winner)
        exs = []
        for obs, pol, mask, rnd, pov in x["hist"]:
            exs.append((obs, pol, np.float32(value_target(x["rounds"], rnd, pov, w)), mask))
        out.append(exs); stats["games"] += 1; stats["stored"] += len(exs)
        if frozen and w == x["lseat"]: stats["learner_wins"] += 1
        x["done"] = True

    def decided(x):
        s, g = x["s"], x["g"]
        idx, pol, leaks = s.result()
        assert leaks == 0
        idx = [int(a) for a in idx]
        if x["who"] == "L":
            pov = g.cur
            obs = np.asarray(g.obs(pov), np.float32)
            p = np.zeros(N_ACT, np.float32); p[idx] = pol
            m = np.zeros(N_ACT, bool); m[idx] = True
            x["hist"].append((obs, p, m, len(x["rounds"]), pov))
            tot = float(np.sum(np.asarray(pol, np.float64)))               # selfplay.rs: sample from the policy
            u = x["act"].random() * tot; pick = len(pol) - 1
            for i, v in enumerate(pol):
                u -= float(v)
                if u < 0: pick = i; break
            a = idx[pick]
        else:
            a = idx[s.chosen()]
            if cfg.get("trace") is not None: cfg["trace"].append((x["seed"], g, a))      # tests only
        stats["decisions"] += 1
        x["g"] = g.step(a); x["moves"] += 1; x["s"] = x["req"] = None

    for x in G: start(x)
    while True:
        live = [x for x in G if not x["done"]]
        if not live: break
        L = [x for x in live if x["who"] == "L"]; F = [x for x in live if x["who"] == "F"]
        ans = {}
        if L:
            X = np.stack([np.asarray(x["req"][0], np.float32) for x in L])
            lg = [np.asarray(x["req"][1], np.int64) for x in L]
            offs = np.concatenate([[0], np.cumsum([len(v) for v in lg])])
            pri, val = eval_obs(fast, X, np.concatenate(lg), offs)
            for i, x in enumerate(L): ans[id(x)] = (pri[offs[i]:offs[i + 1]], float(val[i]))
        if F and cfg.get("frozen_batched"):                               # faster; float rounding differs a little
            X = np.stack([np.asarray(x["req"][0], np.float32) for x in F])
            lg = [np.asarray(x["req"][1], np.int64) for x in F]
            offs = np.concatenate([[0], np.cumsum([len(v) for v in lg])])
            pri, val = eval_obs(ffast, X, np.concatenate(lg), offs)
            for i, x in enumerate(F): ans[id(x)] = (pri[offs[i]:offs[i + 1]], float(val[i]))
        elif F:
            for x in F:                                                   # one position at a time, as az_eval
                p, v = fev(np.asarray(x["req"][0]), list(x["req"][1]))
                ans[id(x)] = (np.asarray(p, np.float32), float(v))
        for x in live:
            p, v = ans[id(x)]
            nxt = x["s"].answer(p.astype(np.float32), v)
            if nxt is None:
                decided(x); start(x)
            else:
                x["req"] = nxt
    return out, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True); ap.add_argument("--frozen", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--games-per-iter", type=int, default=200); ap.add_argument("--grad-steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--buffer", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--sims", type=int, default=800)
    ap.add_argument("--K", type=int, default=2); ap.add_argument("--temp-moves", type=int, default=30)
    ap.add_argument("--frozen-sims", type=int, default=0, help="frozen side's simulations (0 = --sims)")
    ap.add_argument("--frozen-K", type=int, default=0, help="frozen side's deals (0 = --K)")
    ap.add_argument("--frozen-lambda", type=float, default=3.0, help="frozen side's noise-aware root lambda (play-time 3)")
    ap.add_argument("--frozen-batched", action="store_true", help="evaluate the frozen side's positions in batches "
                    "(faster; float rounding differs from the play-time bot's one-at-a-time evaluation, so its moves "
                    "can differ in rare near-ties)")
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--sp-batch", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=10); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-seconds", type=float, default=0)
    a = ap.parse_args(argv)
    from neural.network import net_from_state
    from training.compact_buffer import CompactReplay, compact
    from training.trainer import Trainer
    from train import cpu_state, atomic_save
    os.makedirs(a.out, exist_ok=True)
    st_path, buf_path, mpath = (os.path.join(a.out, n) for n in ("state.pt", "buffer.pkl", "metrics.jsonl"))
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    net = net_from_state(torch.load(a.init, map_location="cpu", weights_only=False)["model_state"])
    assert net.input_block[0].in_features == 458 and getattr(net, "score_head", None) is None, "needs a 458-input net without score head"
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-4)
    buf, it0, total_games = CompactReplay(a.buffer, 458, N_ACT), 0, 0
    if os.path.exists(st_path):
        st = torch.load(st_path, map_location="cpu", weights_only=False)
        net.load_state_dict(st["model_state"]); opt.load_state_dict(st["optimizer_state"])
        it0, total_games = st["iter"], st["total_games"]
        if os.path.exists(buf_path): buf = CompactReplay.load(buf_path)
        print(f"resuming at iteration {it0} ({total_games} games, buffer {len(buf)})", flush=True)
    else:
        json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=2)
        atomic_save({"model_state": net.state_dict(), "iter": 0}, os.path.join(a.out, "ckpt_iter000.pt"))
    trainer = Trainer(net, opt, None, buf, batch_size=a.batch, log_dir=a.out, checkpoint_dir=a.out)
    cfg = dict(sims=a.sims, k=a.K, temp_moves=a.temp_moves, fsims=a.frozen_sims or a.sims, fk=a.frozen_K or a.K,
               flam=a.frozen_lambda, frozen_batched=a.frozen_batched)
    pool = Pool(a.procs) if a.procs > 1 else None
    t_start = time.time()
    try:
        for it in range(it0 + 1, a.iters + 1):
            t = time.time(); sd = cpu_state(net)
            seeds = [a.seed * 1_000_003 + it * 10_000 + g for g in range(a.games_per_iter)]
            n_chunks = max(1, a.procs)
            chunks = [seeds[i::n_chunks] for i in range(n_chunks)]
            jobs = [(sd, a.frozen, ch[j:j + a.sp_batch], cfg) for ch in chunks for j in range(0, len(ch), a.sp_batch)]
            res = pool.map(play_games, jobs) if pool else [play_games(j) for j in jobs]
            games = [g for r, _ in res for g in r]
            st = {k: sum(s[k] for _, s in res) for k in res[0][1]}
            for g in games: buf.add_compact([compact(e) for e in g])
            total_games += st["games"]; sp_s = time.time() - t
            t = time.time(); pl, vl = [], []
            for _ in range(a.grad_steps):
                m = trainer.train_step()
                if m: pl.append(m["policy_loss"]); vl.append(m["value_loss"])
            tr_s = time.time() - t
            wall = time.time() - t_start
            rec = dict(iter=it, games=st["games"], total_games=total_games, stored_positions=st["stored"],
                       decisions=st["decisions"], buffer=len(buf),
                       learner_win_rate=round(st["learner_wins"] / st["games"], 4) if a.frozen else None,
                       policy_loss=round(float(np.mean(pl)), 4) if pl else None,
                       value_loss=round(float(np.mean(vl)), 4) if vl else None,
                       selfplay_seconds=round(sp_s, 1), train_seconds=round(tr_s, 1), wall=round(wall, 1),
                       games_per_hour=round(st["games"] / max(sp_s + tr_s, 1e-9) * 3600, 1),
                       positions_per_hour=round(st["stored"] / max(sp_s + tr_s, 1e-9) * 3600, 1))
            with open(mpath, "a") as f: f.write(json.dumps(rec) + "\n")
            print(f"iter {it}  games {total_games}  " + (f"learner {rec['learner_win_rate']:.3f}  " if a.frozen else "")
                  + f"ploss {rec['policy_loss']}  vloss {rec['value_loss']}  sp {sp_s:.0f}s tr {tr_s:.0f}s", flush=True)
            if it % a.save_every == 0:
                atomic_save({"model_state": net.state_dict(), "iter": it}, os.path.join(a.out, f"ckpt_iter{it:03d}.pt"))
            buf.dump(buf_path)
            atomic_save(dict(model_state=net.state_dict(), optimizer_state=opt.state_dict(), iter=it,
                             total_games=total_games), st_path)
            stop = os.path.exists(os.path.join(a.out, "STOP")) or (a.max_seconds and time.time() - t_start > a.max_seconds)
            if stop or it == a.iters:
                atomic_save({"model_state": net.state_dict(), "iter": it}, os.path.join(a.out, "final.pt"))
                print(f"stopped after iteration {it}", flush=True); break
    finally:
        trainer.close() if hasattr(trainer, "close") else None
        if pool: pool.close(); pool.join()


if __name__ == "__main__":
    main()
