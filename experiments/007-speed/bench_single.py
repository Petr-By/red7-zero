#!/usr/bin/env python3
"""Single-process cost of one self-play position (200 sims, K=4) for each engine and lockstep batch size.

  python experiments/007-speed/bench_single.py [--games 4]
Prints ms per position. The same seeds are played every time, so the numbers are comparable.
"""
import argparse, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import torch
torch.set_num_threads(1); torch.manual_seed(0)
from neural.network import Red7Net
from neural.fast_net import FastNet
from training.self_play import SelfPlayWorker

ap = argparse.ArgumentParser(); ap.add_argument("--games", type=int, default=4); ap.add_argument("--sims", type=int, default=200)
a = ap.parse_args()
net = Red7Net().eval(); fast = FastNet(net)
seeds = list(range(1, a.games + 1))

def run(name, ev, batch):
    w = SelfPlayWorker(net, num_simulations=a.sims, num_determinizations=4, value_mode="mix", evaluator=ev)
    t = time.perf_counter(); g = w.generate_games(seeds, batch=batch); dt = time.perf_counter() - t
    n = sum(len(x) for x in g)
    print(f"{name:26s} {n:4d} positions {dt:6.1f}s  {1e3 * dt / n:6.1f} ms/position", flush=True)

run("torch evaluator, batch 1", None, 1)
run("fast numpy, batch 1", fast, 1)
for b in (2, 4, 8, 16):
    run(f"fast numpy, batch {b}", fast, b)
