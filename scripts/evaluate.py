#!/usr/bin/env python3
"""Seat-balanced head-to-head evaluation with 95% Wilson CI. Saves JSON next to an experiment.

  python scripts/evaluate.py greedy random --games 1000
  python scripts/evaluate.py mcts:100 greedy --games 200 --out experiments/001-x/eval_mcts_vs_greedy.json
  python scripts/evaluate.py az-honest:runs/x/ckpt_iter010.pt:100:4 greedy --games 200

Bot specs: random | greedy | mcts:<sims> (oracle, cheats) | oracle:<sims> (= uct:, cheats) | split:<sims>:<K>[:agg] | fair:<sims>:<K>[:agg] | az-leaky:<ckpt|initN>:<sims> | az-honest:<ckpt|initN>:<sims>:<K> | ppo:<ckpt> | az-raw:<ckpt> | ppo-search:<ckpt>:<sims>:<K>
Game i uses seed i; bot A sits in seat 0 on even games, seat 1 on odd games.
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from game.engine import play_full_game
from evaluation.bots import RandomBot, GreedyBot, MCTSBot


def make_bot(spec, seed):
    kind, *rest = spec.split(":")
    if kind == "random": return RandomBot(seed=seed)
    if kind == "greedy": return GreedyBot()
    if kind == "mcts":   return MCTSBot(num_simulations=int(rest[0]))
    kind = "uct" if kind == "oracle" else kind   # "oracle" = clearer name for the cheating one-tree UCT
    if kind in ("uct", "split", "fair"):
        # uct:<sims>[:<agg>] (one tree, true state = cheats) | split:<sims>:<K>[:<agg>] (K trees, true state)
        # | fair:<sims>:<K>[:<agg>] (K trees on sampled worlds = honest).  agg = visits|value
        from evaluation.uct_bots import UCTBot
        mode = {"uct": "true", "split": "true_split", "fair": "fair"}[kind]
        sims = int(rest[0]); K = int(rest[1]) if kind != "uct" else 1
        agg = rest[2] if kind != "uct" and len(rest) > 2 else (rest[1] if kind == "uct" and len(rest) > 1 else "visits")
        return UCTBot(sims=sims, mode=mode, determinizations=K, agg=agg, seed=seed)
    if kind == "az-raw":                              # az-raw:<ckpt> = AlphaZero net's policy alone, most likely move, NO search
        import torch
        from neural.network import net_from_state
        from evaluation.ppo_bot import RawPolicyBot
        return RawPolicyBot(net_from_state(torch.load(rest[0], map_location="cpu")["model_state"]))
    if kind == "ppo-search":                          # ppo-search:<ckpt>:<sims>:<K>[:noshift] = PPO net inside the honest Rust search
        from evaluation.ppo_bot import PPOSearchBot
        return PPOSearchBot(rest[0], int(rest[1]), int(rest[2]), seed=seed, shift=not (len(rest) > 3 and rest[3] == "noshift"))
    if kind == "ppo":                                 # ppo:<ckpt> = PPO policy (training/ppo.py), most likely move, no search
        from evaluation.ppo_bot import PPOBot
        return PPOBot(rest[0], seed=seed)
    if kind in ("az", "az-leaky", "az-honest", "azr-honest"):    # "az" = old name of az-leaky; azr-honest = same as az-honest with the Rust search
        # az-leaky:<ckpt|init<seed>>:<sims>            AlphaZero search on the TRUE state (sees hidden cards)
        # az-honest:<ckpt|init<seed>>:<sims>:<K>       AlphaZero search over K sampled worlds (honest)
        # <ckpt> = path to a .pt with "model_state"; "init<seed>" = freshly initialised, UNTRAINED net (baseline)
        import torch
        from neural.network import Red7Net
        if rest[0].startswith("init"):
            torch.manual_seed(int(rest[0][4:] or 0)); net = Red7Net()
        else:
            from neural.network import net_from_state
            net = net_from_state(torch.load(rest[0], map_location="cpu")["model_state"])
        net.eval(); sims = int(rest[1])
        if kind == "azr-honest":
            from evaluation.rust_bots import RustHonestAZBot
            return RustHonestAZBot(net, num_simulations=sims, num_determinizations=int(rest[2]), seed=seed)
        if kind == "az-honest":
            from evaluation.az_bots import HonestAZBot
            return HonestAZBot(net, num_simulations=sims, num_determinizations=int(rest[2]), seed=seed)
        from evaluation.bots import AlphaZeroBot
        return AlphaZeroBot(net, num_simulations=sims)
    raise SystemExit(f"unknown bot spec {spec}")


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--games", type=int, default=200); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--action-rules", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    A, B = make_bot(a.a, 1), make_bot(a.b, 2)
    wins_a = seat0 = rounds = 0; sa = sb = 0.0; t0 = time.time()
    for i in range(a.games):
        s = a.seed0 + i; a_first = (i % 2 == 0)
        r = play_full_game(A if a_first else B, B if a_first else A, action_rules=a.action_rules, seed=s)
        a_seat = 0 if a_first else 1
        wins_a += r["winner"] == a_seat; seat0 += r["winner"] == 0; rounds += r["rounds"]
        sa += r["scores"][a_seat]; sb += r["scores"][1 - a_seat]
    n = a.games; lo, hi = wilson(wins_a, n); l0, h0 = wilson(seat0, n)
    res = dict(a=a.a, b=a.b, games=n, action_rules=a.action_rules, seed0=a.seed0,
               win_rate_a=wins_a / n, ci95_a=[lo, hi], seat0_win_rate=seat0 / n, ci95_seat0=[l0, h0],
               avg_rounds=rounds / n, avg_score_a=sa / n, avg_score_b=sb / n, seconds=round(time.time() - t0, 1))
    print(f"{a.a} vs {a.b}: A wins {wins_a}/{n} = {wins_a/n:.3f}  95% CI [{lo:.3f}, {hi:.3f}] | "
          f"seat-0 wins {seat0/n:.3f} | rounds {rounds/n:.1f} | score A {sa/n:.1f} B {sb/n:.1f} | {res['seconds']}s")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
