#!/usr/bin/env python3
"""Seat-balanced head-to-head runs for exp 004 (parallel over game chunks, 4 processes).

  python experiments/004-honest-search/run_compare.py az-leaky:50 az-honest:50:4 --games 200 --out experiments/004-honest-search/leaky_vs_honest.json

Specs:  az-leaky:<sims>   AlphaZero search on the true state (mcts/search.py): sees hidden cards ("leaky")
        az-honest:<sims>:<K>  AlphaZero honest search (mcts/honest_search.py), K sampled worlds
        random | greedy | fair:<sims>:<K>[:agg] | oracle:<sims>   (as in scripts/evaluate.py)
Both network bots use the SAME untrained Red7Net (torch.manual_seed(env NET_SEED, default 0)): the comparison isolates the information
the search uses, not network quality. Game i uses seed seed0+i; bot A sits in seat 0 on even games.
"""
import argparse, json, os, sys, time, random
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate import make_bot, wilson
from game.engine import play_full_game


if os.environ.get("PATCH_TERMINAL") == "1":
    # RUNTIME patch only (no repo file changed): mcts/search.py reads the terminal value from state.current_player,
    # but the engine does not advance current_player when a round ends, so the sign is flipped relative to what
    # backprop/selection assume and forfeiting looks great. Correct perspective = the opponent of the last mover.
    import numpy as _np
    from mcts.search import MCTSSearch as _S
    def _fixed_terminal(self, state):
        pov = 1 - state.current_player
        if state.game_over:
            return 1.0 if state.game_winner == pov else -1.0
        if state.round_over:
            return float(_np.tanh((state.scores[pov] - state.scores[1 - pov]) / 20.0))
        return 0.0
    _S._terminal_value = _fixed_terminal


def make(spec, seed):
    kind, *rest = spec.split(":")
    if kind in ("az-leaky", "az-honest"):
        import torch
        from neural.network import Red7Net
        torch.manual_seed(int(os.environ.get('NET_SEED', 0))); net = Red7Net().eval(); torch.set_num_threads(1)
        if kind == "az-leaky":
            from evaluation.bots import AlphaZeroBot
            return AlphaZeroBot(net, num_simulations=int(rest[0]))
        from evaluation.az_bots import HonestAZBot
        return HonestAZBot(net, num_simulations=int(rest[0]), num_determinizations=int(rest[1]), seed=seed)
    return make_bot(spec, seed)


def job(args):
    a, b, start, n, seed0 = args
    random.seed(seed0 + start); import numpy as np; np.random.seed(seed0 + start)
    A, B = make(a, seed0 + start), make(b, seed0 + start + 1)
    wins = rounds = 0; t0 = time.time()
    for i in range(start, start + n):
        a_first = i % 2 == 0
        r = play_full_game(A if a_first else B, B if a_first else A, seed=seed0 + i)
        wins += r["winner"] == (0 if a_first else 1); rounds += r["rounds"]
    return wins, rounds, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--games", type=int, default=200); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--out")
    x = ap.parse_args()
    chunk = max(2, (x.games // x.procs) // 2 * 2)                      # even chunk size keeps seats balanced
    jobs = [(x.a, x.b, s, min(chunk, x.games - s), x.seed0) for s in range(0, x.games, chunk)]
    t0 = time.time()
    with Pool(x.procs) as p: res = p.map(job, jobs)
    wins = sum(r[0] for r in res); rounds = sum(r[1] for r in res); n = x.games
    lo, hi = wilson(wins, n)
    out = dict(patched=os.environ.get('PATCH_TERMINAL') == '1', net_seed=int(os.environ.get('NET_SEED', 0)), a=x.a, b=x.b, games=n, seed0=x.seed0, wins_a=wins, win_rate_a=wins / n, ci95=[lo, hi],
               mean_rounds=rounds / n, seconds=round(time.time() - t0, 1))
    print(json.dumps(out))
    if x.out: json.dump(out, open(x.out, "w"), indent=2)
