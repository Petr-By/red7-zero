"""Exp 047: when does continued training from iteration 360 lose strength? 360 vs checkpoints of exp 044's control
arm C (warm start from 360, current rules, 4 h), both with 200-sim search K=4 (neutral give-up prior), 200 games per
checkpoint, seats alternate. Iteration 0 = 360's own weights (sanity check, ~50%)."""
import json, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
from fgauntlet import run_pair
from evaluate import wilson

O = "experiments/029-full-rules-first-agents/az/ckpt_iter360.pt"
ITERS = [0, 10, 30, 60, 100, 150, 200]
GAMES, CHUNK = 200, 50

if __name__ == "__main__":
    jobs = [(f"az-search:{O}:200:4", f"az-search:experiments/044-game-win-values/armC/ckpt_iter{i:03d}.pt:200:4", CHUNK,
             100000 * k + 1000 * j) for k, i in enumerate(ITERS) for j in range(GAMES // CHUNK)]
    t0 = time.time(); res = []
    with Pool(9) as pool:
        for r in pool.imap_unordered(run_pair, jobs):
            res.append(r); print(f"[{len(res)}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    summary = []
    for i in ITERS:
        rs = [r for r in res if r["b"].endswith(f"ckpt_iter{i:03d}.pt:200:4")]
        w = sum(r["games"] - r["wins_a"] for r in rs); n = sum(r["games"] for r in rs); lo, hi = wilson(w, n)
        summary.append(dict(iteration=i, games=n, wins_ckpt=w, win_rate_ckpt=w / n, ci95=[lo, hi]))
        print(f"C iteration {i:3d} vs 360: {w}/{n} = {w / n:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
    json.dump(dict(summary=summary, chunks=res), open(os.path.join(HERE, "result.json"), "w"), indent=1)
