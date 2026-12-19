#!/usr/bin/env python3
"""Resumable PPO self-play training for Red7 (model-free baseline, no tree search). See training/ppo.py.

  python scripts/train_ppo.py --out runs/ppo1 --iters 200

Each iteration: (1) play complete self-play games until --decisions-per-iter decisions are collected (both seats =
current policy, moves sampled from the policy), (2) --epochs passes of clipped PPO updates over them,
(3) every --eval-every iterations: the greedy policy (most likely legal move, no search) plays seat-balanced complete
games against fixed opponents (scripts/evaluate.py specs), win rate + 95% Wilson interval.
Writes config.json, metrics.jsonl, state.pt (resume: rerun the same command), ckpt_iterNNN.pt (usable as
evaluation/ppo_bot.PPOBot(path)). --max-seconds or a STOP file in --out stops cleanly after an iteration.
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import torch

from training.ppo import PPONet, VecGames, advantages, ppo_update
from evaluate import make_bot, wilson


def _eval_task(a):
    torch.set_num_threads(1)
    ck, opp, start, n, seed0 = a
    net = PPONet(hidden=ck["hidden"], blocks=ck["blocks"], obs_dim=ck["obs_dim"], act_dim=ck["act_dim"])
    net.load_state_dict(ck["model_state"]); net.eval()
    wins = 0
    if ck.get("rules", "old") == "full":                      # full rules: r7core.FGame
        from evaluation.ppo_bot import FastPPO
        from evaluation.full_play import NetF, make_fbot, play_fgame
        f = FastPPO(net)
        bot, other = NetF(lambda o, l: f(o.astype(np.float64), l)), make_fbot(opp, seed0 + start)
        for i in range(start, start + n):
            first = i % 2 == 0
            w, _, _ = play_fgame(bot if first else other, other if first else bot, seed0 + i)
            wins += w == (0 if first else 1)
        return wins, n
    from evaluation.ppo_bot import PPOBot
    from game.engine import play_full_game
    bot, other = PPOBot(net), make_bot(opp, seed0 + start)
    for i in range(start, start + n):
        first = i % 2 == 0
        r = play_full_game(bot if first else other, other if first else bot, seed=seed0 + i)
        wins += r["winner"] == (0 if first else 1)
    return wins, n


def evaluate(pool, ck, opps, games, procs, seed0=20_000_000):
    out = {}
    for opp in opps:
        chunk = max(2, (games // max(procs, 1)) // 2 * 2)
        tasks = [(ck, opp, s, min(chunk, games - s), seed0) for s in range(0, games, chunk)]
        res = pool.map(_eval_task, tasks) if pool else [_eval_task(t) for t in tasks]
        w, n = sum(r[0] for r in res), sum(r[1] for r in res)
        lo, hi = wilson(w, n)
        out[opp] = dict(wins=w, games=n, win_rate=round(w / n, 4), ci95=[round(lo, 4), round(hi, 4)])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--decisions-per-iter", type=int, default=32768, help="self-play decisions per iteration (~110 per game)")
    ap.add_argument("--envs", type=int, default=128, help="games played in lockstep")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01, help="entropy bonus (keeps the policy exploring)")
    ap.add_argument("--vcoef", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.0, help="> 0: stop an update's epochs early when the policy moved this far (KL)")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--gae", type=float, default=0.95)
    ap.add_argument("--reward", default="shaped", choices=["shaped", "game"])
    ap.add_argument("--lam", type=float, default=0.25, help="weight of the game result in shaped rewards (as --value-lambda)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--eval-opponents", default="random,greedy")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4, help="processes for evaluation; also torch threads for updates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rules", default="old", choices=["old", "full"], help="old = advanced draw only (exp 000-028); full = advanced rules with actions")
    ap.add_argument("--init", default="", help="start from this PPO checkpoint's weights (warm start)")
    ap.add_argument("--opponent", default="", help="exploiter mode: frozen opponent az:<ckpt> (AlphaZero net, old rules), azf:<ckpt> (full-rules AlphaZero net) or ppo:<ckpt>, plays its most likely move; only the learner is trained")
    ap.add_argument("--max-seconds", type=float, default=0)
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    st_path, mpath = os.path.join(a.out, "state.pt"), os.path.join(a.out, "metrics.jsonl")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(a.procs)
    from training.ppo import RULESETS
    G = RULESETS[a.rules]
    net = PPONet(a.hidden, a.blocks, obs_dim=G.obs_dim, act_dim=G.act_dim)
    if a.init:
        src = torch.load(a.init, map_location="cpu", weights_only=False)["model_state"]
        w = src["inp.weight"]
        if w.shape[1] < G.obs_dim:                      # exp 075: older full-rules nets read fewer inputs (311 / 409):
            src = dict(src)                             # zero weights for the new ones, so it plays identically
            src["inp.weight"] = torch.cat([w, torch.zeros(w.shape[0], G.obs_dim - w.shape[1], dtype=w.dtype)], 1)
        net.load_state_dict(src)
    opponent = None
    if a.opponent:
        kind, path = a.opponent.split(":", 1)
        if kind == "azf":                               # exp 075: full-rules AlphaZero net, moves exactly as the az: bot
            from training.az_opponent import AZOpponent
            opponent = AZOpponent(path)
        elif kind == "az":
            from neural.network import net_from_state
            opponent = net_from_state(torch.load(path, map_location="cpu", weights_only=False)["model_state"]).eval()
        else:
            from evaluation.ppo_bot import load_ppo
            opponent = load_ppo(path).eval()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    it0, total_games, total_dec = 0, 0, 0
    if os.path.exists(st_path):
        st = torch.load(st_path, map_location="cpu", weights_only=False)
        net.load_state_dict(st["model_state"]); opt.load_state_dict(st["optimizer_state"])
        it0, total_games, total_dec = st["iter"], st["total_games"], st["total_decisions"]
        print(f"resuming at iteration {it0} ({total_games} games)", flush=True)
    else:
        json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=2)
    opps = [o for o in a.eval_opponents.split(",") if o]
    pool = Pool(a.procs) if a.procs > 1 and opps else None
    t_start = time.time()

    def ck():
        return dict(model_state={k: v.detach().clone() for k, v in net.state_dict().items()},
                    hidden=a.hidden, blocks=a.blocks, obs_dim=G.obs_dim, act_dim=G.act_dim, rules=a.rules,
                    iter=it, total_games=total_games)

    def log(rec):
        with open(mpath, "a") as f: f.write(json.dumps(rec) + "\n")

    try:
        it = it0
        if it0 == 0 and opps:
            t = time.time(); ev = evaluate(pool, ck(), opps, a.eval_games, a.procs)
            log(dict(iter=0, total_games=0, eval=ev, eval_seconds=round(time.time() - t, 1)))
            print("iter   0  BASELINE  " + "  ".join(f"vs {o} {v['win_rate']*100:.0f}%" for o, v in ev.items()), flush=True)
        env = VecGames(a.envs, a.seed * 1_000_003 + it0, a.reward, a.lam, rules=a.rules)
        for it in range(it0 + 1, a.iters + 1):
            env.rng = np.random.default_rng(a.seed * 1_000_003 + it)          # reproducible after resume
            t = time.time(); net.eval()
            b = env.collect(net, a.decisions_per_iter, opponent=opponent)
            games = len(env.results); total_games += games; total_dec += len(b.act); sp = time.time() - t
            t = time.time(); net.train()
            adv, ret = advantages(b, a.gamma, a.gae)
            stats = ppo_update(net, opt, b, range(len(b.act)), adv, ret, a.epochs, a.minibatch, a.clip, a.vcoef, a.ent, a.target_kl)
            tr = time.time() - t
            train_wr = round(env.learner_wins / max(games, 1), 4) if opponent is not None else None
            rec = dict(iter=it, train_win_rate=train_wr, total_games=total_games, total_decisions=total_dec, games=games, decisions=len(b.act),
                       mean_return=round(float(ret.mean()), 4), selfplay_seconds=round(sp, 1), train_seconds=round(tr, 1), **stats)
            line = (f"iter {it:3d}  games {total_games:7d}  " + (f"train-win {train_wr:.3f}  " if train_wr is not None else "") + f"ent {stats['ent']:.3f}  kl {stats['kl']:.4f}  "
                    f"clip {stats['clipfrac']:.3f}  vloss {stats['vl']:.4f}  sp {sp:.0f}s tr {tr:.0f}s")
            if opps and (it % a.eval_every == 0 or it == a.iters):
                net.eval(); t = time.time(); ev = evaluate(pool, ck(), opps, a.eval_games, a.procs)
                rec["eval"], rec["eval_seconds"] = ev, round(time.time() - t, 1)
                line += "\n          " + "  ".join(f"vs {o} {v['win_rate']*100:.0f}% [{v['ci95'][0]*100:.0f},{v['ci95'][1]*100:.0f}]" for o, v in ev.items())
            rec["wall"] = round(time.time() - t_start, 1)
            log(rec); print(line, flush=True)
            if it % a.save_every == 0 or it == a.iters:
                torch.save(ck(), os.path.join(a.out, f"ckpt_iter{it:03d}.pt"))
            tmp = st_path + ".tmp"
            torch.save(dict(model_state=net.state_dict(), optimizer_state=opt.state_dict(), iter=it,
                            total_games=total_games, total_decisions=total_dec), tmp); os.replace(tmp, st_path)
            if os.path.exists(os.path.join(a.out, "STOP")):
                print(f"STOP file found after iteration {it}", flush=True); break
            if a.max_seconds and time.time() - t_start > a.max_seconds:
                print(f"--max-seconds reached after iteration {it}; rerun the same command to continue", flush=True); break
    finally:
        if pool: pool.close(); pool.join()


if __name__ == "__main__":
    main()
