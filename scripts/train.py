#!/usr/bin/env python3
"""Resumable AlphaZero training for Red7 with HONEST self-play and a measured learning curve.

  python scripts/train.py --out runs/r001 --iters 30 --games-per-iter 100 --sims 100 --K 4 --procs 8

Each iteration: (1) self-play games with the honest search (K sampled worlds; --K 0 = old leaky search),
(2) --grad-steps gradient steps on a replay buffer, (3) evaluation of the current net (same search, temperature 0,
seat-balanced complete games to 40 points) against fixed opponents, win rate + 95% Wilson CI.
Iteration 0 = the UNTRAINED net = the baseline the curve starts from.

Everything lands in --out:  config.json | metrics.jsonl (one line per iteration, with seconds per phase) |
state.pt + buffer.pkl (resume: rerun the SAME command, it continues; --iters is the total target) |
ckpt_iterNNN.pt (model only; every --save-every iterations + last; usable as az-honest:<path>:<sims>:<K> in
scripts/evaluate.py and scripts/gauntlet.py).  --max-seconds or a file named STOP in --out stops cleanly after the current iteration.
"""
import argparse, json, os, sys, time, random
from multiprocessing import Pool

# one BLAS thread per worker process: the parallelism is across processes, extra BLAS threads only oversubscribe the CPU
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import torch

from neural.network import Red7Net
from training.compact_buffer import CompactReplay, compact, forfeit_mass
from training.trainer import Trainer
from evaluate import make_bot, wilson


# ----------------------------------------------------------------------------- worker tasks (top level: picklable)
def _apply_round_table():
    """exp 044: value finished rounds by the expected game result for the scores (r7core round table), if
    R7_ROUND_TABLE names a JSON file with 1600 values (index a * 40 + b). Per process, so also in every worker."""
    path = os.environ.get("R7_ROUND_TABLE")
    if path:
        import r7core
        r7core.set_round_table([float(x) for x in json.load(open(path))["table"]])


def _init_worker():
    torch.set_num_threads(1)
    _apply_round_table()


def _net_from(state):
    from neural.network import net_from_state          # size inferred from the weights (any --hidden/--blocks)
    return net_from_state(state)


def _selfplay_task(a):
    """Play a chunk of games in lockstep (one network batch per search step across the chunk) -> list of games."""
    state, seeds, sims, K, temp_moves, vmode, vlam, engine, batch = a
    net = _net_from(state)
    if engine == "full":                                   # full rules (r7core.FSelfPlay)
        from neural.fast_net import FastNet
        from training.rust_selfplay import generate_games
        return [[compact(e) for e in g] for g in generate_games(FastNet(net), seeds, sims, K, temp_moves, vmode, vlam, batch, rules="full")]
    if engine == "rust":                                   # rules + search in Rust (r7core), numpy network batches
        from neural.fast_net import FastNet
        from training.rust_selfplay import generate_games
        return [[compact(e) for e in g] for g in generate_games(FastNet(net), seeds, sims, K, temp_moves, vmode, vlam, batch)]
    from training.self_play import SelfPlayWorker
    ev = None
    if engine == "fast" and K > 0:
        from neural.fast_net import FastNet
        ev = FastNet(net)
    w = SelfPlayWorker(net, num_simulations=sims, temperature_threshold=temp_moves, num_determinizations=K,
                       value_mode=vmode, value_lambda=vlam, evaluator=ev)
    return [[compact(e) for e in g] for g in w.generate_games(seeds, batch=batch)]


def _az_bot(net, sims, K, seed, engine="fast"):
    if K > 0 and engine == "rust":
        from evaluation.rust_bots import RustHonestAZBot
        return RustHonestAZBot(net, num_simulations=sims, num_determinizations=K, seed=seed)
    if K > 0:
        from evaluation.az_bots import HonestAZBot
        return HonestAZBot(net, num_simulations=sims, num_determinizations=K, seed=seed, fast=(engine == "fast"))
    from evaluation.bots import AlphaZeroBot
    return AlphaZeroBot(net, num_simulations=sims)


def _eval_task(a):
    state, opp, sims, K, start, n, seed0, engine = a
    if engine == "full":
        from evaluation.full_play import NetF, make_fbot, play_fgame
        from neural.fast_net import FastNet
        f = FastNet(_net_from(state))
        def ev(obs, legal):
            p, v = f.trunk(obs[None, :].astype(np.float32)); idx = np.asarray(legal, dtype=np.int64)
            lg = f.P2T[idx] @ p[0] + f.pb2[idx]; e = np.exp(lg - lg.max()); return e / e.sum(), float(v[0])
        bot, other = NetF(ev, sims, K, seed0 + start), make_fbot(opp, seed0 + start)
        wins = 0
        for i in range(start, start + n):
            first = i % 2 == 0
            w, _, _ = play_fgame(bot if first else other, other if first else bot, seed0 + i)
            wins += w == (0 if first else 1)
        return wins, n
    from game.engine import play_full_game
    bot, other = _az_bot(_net_from(state), sims, K, seed0 + start, engine), make_bot(opp, seed0 + start)
    wins = 0
    for i in range(start, start + n):
        first = i % 2 == 0                                   # seat balanced; game i uses seed seed0+i
        r = play_full_game(bot if first else other, other if first else bot, seed=seed0 + i)
        wins += r["winner"] == (0 if first else 1)
    return wins, n


def _map(pool, fn, tasks):
    return [fn(t) for t in tasks] if pool is None else pool.map(fn, tasks, chunksize=1)


# ----------------------------------------------------------------------------------------------------- helpers
def cpu_state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def evaluate(pool, state, opponents, games, sims, K, procs, seed0, engine="fast"):
    out = {}
    for opp in opponents:
        chunk = max(2, (games // max(procs, 1)) // 2 * 2)               # even chunks keep seats balanced
        tasks = [(state, opp, sims, K, s, min(chunk, games - s), seed0, engine) for s in range(0, games, chunk)]
        res = _map(pool, _eval_task, tasks)
        w, n = sum(r[0] for r in res), sum(r[1] for r in res)
        lo, hi = wilson(w, n)
        out[opp] = dict(wins=w, games=n, win_rate=w / n, ci95=[round(lo, 4), round(hi, 4)])
    return out


def fmt_eval(ev):
    return "  ".join(f"vs {o} {v['win_rate']*100:4.0f}% [{v['ci95'][0]*100:.0f},{v['ci95'][1]*100:.0f}]" for o, v in ev.items())


def atomic_save(obj, path):
    tmp = path + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=30, help="total iterations to reach (resume continues towards it)")
    ap.add_argument("--games-per-iter", type=int, default=100)
    ap.add_argument("--grad-steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final", type=float, default=-1, help="if >= 0: cosine-decay the learning rate from --lr to this value over --iters iterations")
    ap.add_argument("--hidden", type=int, default=256, help="network width (default = the net of all earlier experiments)")
    ap.add_argument("--blocks", type=int, default=6, help="residual blocks")
    ap.add_argument("--sims", type=int, default=100, help="total simulations per move (split over K worlds)")
    ap.add_argument("--K", type=int, default=4, help="worlds per move; 0 = leaky search on the true state")
    ap.add_argument("--temp-moves", type=int, default=30, help="moves per game sampled with temperature 1")
    ap.add_argument("--value-mode", default="game", choices=["game", "round", "mix"], help="value target, see training/self_play.py")
    ap.add_argument("--value-lambda", type=float, default=0.5, help="weight of the game result in --value-mode mix")
    ap.add_argument("--buffer", type=int, default=100_000)
    ap.add_argument("--eval-games", type=int, default=100, help="games per opponent per evaluation")
    ap.add_argument("--eval-opponents", default="random,greedy")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--engine", default="fast", choices=["fast", "torch", "rust", "full"], help="fast = numpy forward pass + lockstep batching (same results, ~5x faster); torch = original per-position torch calls; rust = rules and search in the Rust core r7core (needs K > 0); full = the full rules WITH actions (r7core.FSelfPlay, 409 inputs, 296 moves; evaluation opponents use evaluation/full_play.py specs)")
    ap.add_argument("--sp-batch", type=int, default=8, help="games advanced in lockstep inside one worker process (fast engine)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-file", default="STOP", help="if this file exists in --out after an iteration, stop cleanly (touch it to end a long run; delete it before resuming)")
    ap.add_argument("--init", default=None, help="warm start (new run only): load this checkpoint's weights; if it "
                    "has fewer inputs (311 -> 409 -> 458), the new inputs get zero weights, so it starts out playing identically")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after the iteration that crosses this (0 = off)")
    ap.add_argument("--score-beta", type=float, default=0.0, help="exp 051 (full rules): > 0 adds a score head (score "
                    "difference / 20, linear) and the search uses value + beta * clip(score, +-1.5) in self-play")
    ap.add_argument("--gumbel", action="store_true", help="exp 049 (full rules): self-play with the Gumbel AlphaZero root "
                    "(Gumbel-Top-k + sequential halving, move by logit + sigma(q)); policy targets = softmax(logit + "
                    "sigma(completed q)) instead of visit counts. Set in every worker via R7_GUMBEL=1")
    ap.add_argument("--z-lambda", type=float, default=0.0, help="exp 060 (with --gumbel): noise-aware Gumbel root in "
                    "self-play: move and policy target from logit + z_lambda * z (z = value difference to the best root "
                    "move / its standard error across the deals). Set in every worker via R7_Z_LAMBDA")
    ap.add_argument("--z-tau", type=float, default=0.0, help="exp 060 (with --gumbel): shrink z by tau / sqrt(tau^2 + "
                    "se^2) (exp 059). Set in every worker via R7_Z_TAU")
    ap.add_argument("--round-table", default=None, help="exp 044: JSON with a 1600-value round table (expected game "
                    "result for a vs b points); finished rounds are valued by it in the search and the value targets")
    ap.add_argument("--obs", type=int, default=0, help="full engine: network inputs (0 = all 458; 409 = without the "
                    "known-opponent-hand block, the exp 042 control); the net reads the first --obs numbers")
    a = ap.parse_args(argv)
    if (a.z_lambda or a.z_tau) and not a.gumbel:
        ap.error("--z-lambda / --z-tau need --gumbel")

    os.makedirs(a.out, exist_ok=True)
    cfg_path, st_path, buf_path = (os.path.join(a.out, n) for n in ("config.json", "state.pt", "buffer.pkl"))
    metrics_path = os.path.join(a.out, "metrics.jsonl")
    opps = [o for o in a.eval_opponents.split(",") if o]

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    full = a.engine == "full"
    n_obs = (a.obs or 458) if full else 208
    net = Red7Net(obs_size=n_obs, action_size=296 if full else 2500, hidden=a.hidden, num_blocks=a.blocks,
                  score=full and a.score_beta > 0)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-4)
    buf, it0, total_games = CompactReplay(a.buffer, n_obs, 296 if full else 2500), 0, 0
    if os.path.exists(st_path):                                          # ---- resume
        st = torch.load(st_path, map_location="cpu", weights_only=False)
        net.load_state_dict(st["model_state"]); opt.load_state_dict(st["optimizer_state"])
        it0, total_games = st["iter"], st["total_games"]
        if os.path.exists(buf_path): buf = CompactReplay.load(buf_path)
        print(f"resuming at iteration {it0} (total self-play games {total_games}, buffer {len(buf)})", flush=True)
    else:
        json.dump(vars(a), open(cfg_path, "w"), indent=2)
        if a.init:                                                       # ---- warm start
            src = torch.load(a.init, map_location="cpu", weights_only=False)["model_state"]
            dst = net.state_dict()
            for k, w in src.items():
                if k == "input_block.0.weight" and w.shape[1] < dst[k].shape[1]:
                    pad = torch.zeros(dst[k].shape[0], dst[k].shape[1] - w.shape[1], dtype=w.dtype)
                    w = torch.cat([w, pad], 1)
                dst[k] = w
            net.load_state_dict(dst)
            print(f"warm start from {a.init}", flush=True)
    trainer = Trainer(net, opt, None, buf, batch_size=a.batch, log_dir=a.out, checkpoint_dir=a.out)
    if a.gumbel:
        os.environ["R7_GUMBEL"] = "1"
    if a.z_lambda or a.z_tau:                                            # exp 060 (read by the self-play workers)
        os.environ["R7_Z_LAMBDA"] = str(a.z_lambda); os.environ["R7_Z_TAU"] = str(a.z_tau)
        print(f"noise-aware Gumbel root in self-play: z_lambda {a.z_lambda} z_tau {a.z_tau}", flush=True)
    if a.score_beta > 0:                                                 # exp 051 (read by the self-play workers)
        os.environ["R7_SCORE_BETA"] = str(a.score_beta)
    if a.round_table:
        os.environ["R7_ROUND_TABLE"] = os.path.abspath(a.round_table)
        _apply_round_table()
    pool = Pool(a.procs, initializer=_init_worker) if a.procs > 1 else None
    if pool is None: torch.set_num_threads(1)
    t_start = time.time()

    def log_metrics(rec):
        with open(metrics_path, "a") as f: f.write(json.dumps(rec) + "\n")

    def save_model(it, final=False):
        if final or it % a.save_every == 0 or it == 0:
            atomic_save({"model_state": net.state_dict(), "iter": it}, os.path.join(a.out, f"ckpt_iter{it:03d}.pt"))

    try:
        if it0 == 0:                                                     # ---- baseline: the untrained net
            t = time.time(); ev = evaluate(pool, cpu_state(net), opps, a.eval_games, a.sims, a.K, a.procs, 10_000_000, a.engine)
            log_metrics(dict(iter=0, total_games=0, buffer=0, eval=ev, eval_seconds=round(time.time() - t, 1), wall=0))
            print(f"iter  0  BASELINE (untrained)  {fmt_eval(ev)}   [{time.time()-t:.0f}s]", flush=True)
            save_model(0)
            atomic_save(dict(model_state=net.state_dict(), optimizer_state=opt.state_dict(), iter=0, total_games=0), st_path)

        for it in range(it0 + 1, a.iters + 1):
            if a.lr_final >= 0:                                          # cosine learning-rate schedule (optional)
                import math
                lr_now = a.lr_final + (a.lr - a.lr_final) * 0.5 * (1 + math.cos(math.pi * (it - 1) / max(a.iters, 1)))
                for g in opt.param_groups: g["lr"] = lr_now
            # (1) self-play with the current net
            t = time.time(); sd = cpu_state(net)
            seeds = [a.seed * 1_000_003 + it * 10_000 + g for g in range(a.games_per_iter)]
            n_chunks = max(1, min(len(seeds), a.procs * 3))             # a few chunks per process: balances uneven game lengths
            if a.engine in ("rust", "full"):                             # the search is almost free, the network is the cost: one big
                n_chunks = max(1, min(len(seeds), a.procs))              # lockstep batch per process (--sp-batch) amortises it best
            chunks = [seeds[i::n_chunks] for i in range(n_chunks)]
            tasks = [(sd, ch, a.sims, a.K, a.temp_moves, a.value_mode, a.value_lambda, a.engine, a.sp_batch) for ch in chunks]
            games = [g for part in _map(pool, _selfplay_task, tasks) for g in part]
            positions = sum(len(g) for g in games)
            ff = float(np.mean([forfeit_mass(g) for g in games]))
            for g in games: buf.add_compact(g)
            total_games += a.games_per_iter; sp_s = time.time() - t
            # (2) gradient steps
            t = time.time(); pl, vl, sl = [], [], []
            for _ in range(a.grad_steps):
                m = trainer.train_step()
                if m: pl.append(m["policy_loss"]); vl.append(m["value_loss"])
                if m and "score_loss" in m: sl.append(m["score_loss"])
            tr_s = time.time() - t
            rec = dict(iter=it, total_games=total_games, positions=positions, buffer=len(buf), forfeit_mass=round(ff, 4),
                       policy_loss=round(float(np.mean(pl)), 4) if pl else None, value_loss=round(float(np.mean(vl)), 4) if vl else None,
                       selfplay_seconds=round(sp_s, 1), train_seconds=round(tr_s, 1))
            if sl: rec["score_loss"] = round(float(np.mean(sl)), 4)
            # (3) evaluation
            line = (f"iter {it:2d}  games {total_games:5d}  buf {len(buf):6d}  forfeit {ff:.2f}  "
                    f"ploss {rec['policy_loss']}  vloss {rec['value_loss']}" + (f"  sloss {rec['score_loss']}" if sl else "") + f"  sp {sp_s:.0f}s tr {tr_s:.0f}s")
            if it % a.eval_every == 0 or it == a.iters:
                t = time.time(); ev = evaluate(pool, cpu_state(net), opps, a.eval_games, a.sims, a.K, a.procs, 10_000_000, a.engine)
                rec["eval"], rec["eval_seconds"] = ev, round(time.time() - t, 1)
                line += f"\n         {fmt_eval(ev)}   [eval {time.time()-t:.0f}s]"
            rec["wall"] = round(time.time() - t_start, 1)
            log_metrics(rec); print(line, flush=True)
            # checkpoint (buffer first, then state: a crash in between only repeats one iteration of training)
            save_model(it, final=(it == a.iters))
            buf.dump(buf_path)
            atomic_save(dict(model_state=net.state_dict(), optimizer_state=opt.state_dict(), iter=it, total_games=total_games), st_path)
            if os.path.exists(os.path.join(a.out, a.stop_file)):
                print(f"stop file found after iteration {it}; remove {a.stop_file} and rerun the same command to continue", flush=True)
                break
            if a.max_seconds and time.time() - t_start > a.max_seconds:
                print(f"--max-seconds reached after iteration {it}; rerun the same command to continue", flush=True)
                break
    finally:
        trainer.close()
        if pool is not None: pool.close(); pool.join()


if __name__ == "__main__":
    main()
