#!/usr/bin/env python3
"""Standing round-robin gauntlet with 95% Wilson CIs (runs pairs in parallel, 4 processes).

  python scripts/gauntlet.py --games 60 --out experiments/002-gauntlet
  python scripts/gauntlet.py --roster random,greedy,mcts:200,fair:200:5:value,az:checkpoints/x.pt:50

Roster specs are the same as scripts/evaluate.py. Pairs of cheap bots (random/greedy) get 5x games.
Writes <out>/gauntlet.json and <out>/gauntlet.md (win-rate matrix: row beats column).
NOTE: 'uct:' and 'mcts:' bots search the TRUE state (they see hidden cards); 'fair:' bots are honest.
"""
import argparse, itertools, json, os, random, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evaluate import make_bot, wilson
from game.engine import play_full_game

CHEAP = ("random", "greedy")


def run_pair(job):
    a, b, games, seed0 = job
    random.seed(seed0)                    # MCTSBot rollouts use the global RNG
    A, B = make_bot(a, 1), make_bot(b, 2)
    wins = seat0 = 0; t0 = time.time()
    for i in range(games):
        a_first = i % 2 == 0
        r = play_full_game(A if a_first else B, B if a_first else A, seed=seed0 + i)
        wins += r["winner"] == (0 if a_first else 1); seat0 += r["winner"] == 0
    lo, hi = wilson(wins, games)
    return dict(a=a, b=b, games=games, wins_a=wins, win_rate_a=wins / games, ci95=[lo, hi], seat0=seat0 / games,
                seconds=round(time.time() - t0, 1))


def cost(spec):
    parts = spec.split(":"); return int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", default="random,greedy,mcts:50,mcts:200,fair:200:5:value")
    ap.add_argument("--games", type=int, default=60); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default="experiments/gauntlet"); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    roster = a.roster.split(",")
    jobs = []
    for x, y in itertools.combinations(roster, 2):
        g = a.games * 5 if (x.split(":")[0] in CHEAP and y.split(":")[0] in CHEAP) else a.games
        jobs.append((x, y, g, a.seed0))
    jobs.sort(key=lambda j: -(cost(j[0]) + cost(j[1])))        # slow pairs first for load balance
    t0 = time.time(); res = []
    with Pool(a.procs) as pool:
        for r in pool.imap_unordered(run_pair, jobs):
            res.append(r); print(f"[{len(res)}/{len(jobs)}] {r['a']} vs {r['b']}: {r['win_rate_a']:.2f} "
                                 f"[{r['ci95'][0]:.2f},{r['ci95'][1]:.2f}] n={r['games']} ({r['seconds']}s)", flush=True)
    wr = {(r["a"], r["b"]): r["win_rate_a"] for r in res}
    for r in res: wr[(r["b"], r["a"])] = 1 - r["win_rate_a"]
    avg = {x: sum(wr[(x, y)] for y in roster if y != x) / (len(roster) - 1) for x in roster}
    order = sorted(roster, key=lambda x: -avg[x])
    lines = ["| row beats column | " + " | ".join(order) + " | avg |", "|---|" + "---|" * (len(order) + 1)]
    for x in order:
        lines.append(f"| **{x}** | " + " | ".join("-" if x == y else f"{wr[(x, y)]*100:.0f}%" for y in order) + f" | {avg[x]*100:.0f}% |")
    md = "\n".join(lines)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(roster=roster, games_base=a.games, seed0=a.seed0, seconds=round(time.time() - t0, 1), pairs=res, avg_win_rate=avg),
              open(os.path.join(a.out, "gauntlet.json"), "w"), indent=2)
    open(os.path.join(a.out, "gauntlet.md"), "w").write(md + "\n")
    print("\n" + md + f"\n\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
