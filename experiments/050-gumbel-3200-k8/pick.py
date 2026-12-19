"""Exp 050: pick the best of the last three checkpoints (last, last-40, last-80 iterations) by 150 games each against
iteration 360 (Gumbel search 800 sims K=4 vs 360's search 800 sims K=4). Prints only the chosen path on stdout.
(Not named select.py: that shadows the stdlib module, which broke exp 049's job 091.)"""
import glob, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
O = "experiments/029-full-rules-first-agents/az/ckpt_iter360.pt"
it = lambda p: int(re.search(r"iter(\d+)\.pt$", p).group(1))
ck = sorted(glob.glob(os.path.join(HERE, "net", "ckpt_iter*.pt")), key=it)
last = it(ck[-1])
cands = [p for p in ck if it(p) in (last, last - 40, last - 80)]
res = {}
for p in cands:
    rel = os.path.relpath(p, os.path.join(HERE, "..", ".."))
    out = os.path.join(HERE, f"select_{it(p):04d}.json")
    subprocess.run([sys.executable, "scripts/h2h.py", "--a", f"azg-search:{rel}:800:4", "--b", f"az-search:{O}:800:4",
                    "--games", "150", "--chunk", "17", "--procs", "9", "--out", out], check=True, stdout=sys.stderr)
    res[rel] = json.load(open(out))["win_rate_a"]
best = max(res, key=res.get)
json.dump(dict(results=res, best=best), open(os.path.join(HERE, "select.json"), "w"), indent=1)
print(json.dumps(res), file=sys.stderr)
print(best)
