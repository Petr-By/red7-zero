#!/usr/bin/env python3
"""Bradley-Terry / Elo ratings from a gauntlet.json (scripts/gauntlet.py), with bootstrap 95% intervals.

  python scripts/rating.py experiments/009-ladder/gauntlet.json [--anchor random] [--boot 300]

Every pair played contributes wins_a out of games. The model: P(a beats b) = 1 / (1 + 10^((R_b - R_a) / 400)).
Ratings are only defined relative to each other: the anchor player is fixed at 0. Intervals resample each pair's
result from its own binomial (parametric bootstrap). Ratings assume rough transitivity of strength; check the
win-rate matrix in gauntlet.md for cycles (a beats b beats c beats a) before trusting differences of a few points.
"""
import argparse, json, math, os
import numpy as np


def fit(names, pairs, iters=2000):
    """Maximum-likelihood Bradley-Terry via the MM algorithm; returns Elo-scale ratings (mean 0)."""
    n = len(names); ix = {x: i for i, x in enumerate(names)}
    W = np.zeros((n, n)); N = np.zeros((n, n))
    for p in pairs:
        i, j = ix[p["a"]], ix[p["b"]]
        w = min(max(p["wins_a"], 0.5), p["games"] - 0.5)          # 0.5 pseudo-win keeps unbeaten/winless players finite
        W[i, j] += w; W[j, i] += p["games"] - w; N[i, j] += p["games"]; N[j, i] += p["games"]
    s = np.ones(n)
    for _ in range(iters):
        new = np.array([W[i].sum() / sum(N[i, j] / (s[i] + s[j]) for j in range(n) if N[i, j]) for i in range(n)])
        new /= np.exp(np.mean(np.log(new)))
        if np.abs(new - s).max() < 1e-12: s = new; break
        s = new
    return 400 * np.log10(s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("json"); ap.add_argument("--anchor", default=None)
    ap.add_argument("--boot", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    g = json.load(open(a.json)); pairs = g["pairs"]; names = list(g["roster"])
    r0 = fit(names, pairs)
    rng = np.random.default_rng(a.seed); boots = []
    for _ in range(a.boot):
        bp = [dict(p, wins_a=int(rng.binomial(p["games"], p["wins_a"] / p["games"]))) for p in pairs]
        boots.append(fit(names, bp))
    boots = np.array(boots)
    anchor = names.index(a.anchor) if a.anchor in names else None
    if anchor is not None:
        r0 = r0 - r0[anchor]; boots = boots - boots[:, [anchor]]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    order = np.argsort(-r0)
    lines = ["| player | rating | 95% interval |", "|---|---|---|"]
    for i in order: lines.append(f"| {names[i]} | {r0[i]:+.0f} | [{lo[i]:+.0f}, {hi[i]:+.0f}] |")
    out = "\n".join(lines)
    print(out)
    base = os.path.splitext(a.json)[0]
    open(base + "_ratings.md", "w").write(out + "\n")
    json.dump({names[i]: dict(rating=float(r0[i]), lo=float(lo[i]), hi=float(hi[i])) for i in range(len(names))},
              open(base + "_ratings.json", "w"), indent=2)


if __name__ == "__main__":
    main()
