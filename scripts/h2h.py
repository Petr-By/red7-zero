#!/usr/bin/env python3
"""Head to head between two full-rules bots (specs as in evaluation/full_play.make_fbot), split into chunks over
processes; seats alternate inside each chunk. Writes a JSON with the chunks and the Wilson 95% interval.

  python scripts/h2h.py --a azg-search:<new>:1600:4 --b az-search:<360>:1600:4 --games 1000 --procs 9 --out res.json
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fgauntlet import run_pair
from evaluate import wilson


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=1000); ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--procs", type=int, default=9); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n_chunks = (a.games + a.chunk - 1) // a.chunk
    jobs = [(a.a, a.b, min(a.chunk, a.games - i * a.chunk), a.seed * 10_000_000 + 1000 * i) for i in range(n_chunks)]
    t0 = time.time(); res = []
    with Pool(a.procs) as pool:
        for r in pool.imap_unordered(run_pair, jobs):
            res.append(r)
            w = sum(x["wins_a"] for x in res); n = sum(x["games"] for x in res)
            print(f"[{len(res)}/{len(jobs)}] {time.time() - t0:.0f}s  A {w}/{n} = {w / n:.3f}", flush=True)
    w = sum(x["wins_a"] for x in res); n = sum(x["games"] for x in res); lo, hi = wilson(w, n)
    out = dict(a=a.a, b=a.b, games=n, wins_a=w, win_rate_a=w / n, ci95=[lo, hi], seconds=time.time() - t0, chunks=res)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"A vs B: {w}/{n} = {w / n:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)


if __name__ == "__main__":
    main()
