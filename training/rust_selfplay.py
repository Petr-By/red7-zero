"""Self-play with the Rust core (r7core): the game rules and the whole honest PUCT search run in Rust, Python only
answers the network evaluations in batches (numpy FastNet). Same data format as SelfPlayWorker.generate_games."""
from __future__ import annotations
from typing import List, Optional, Sequence

import numpy as np

from neural.encoder import ACTION_DIM


SCORE_CLIP = 1.5       # same as r7core search.rs SCORE_CLIP


def score_beta() -> float:
    """exp 051: weight of the linear score term in the search's value (env R7_SCORE_BETA; 0 = off)."""
    import os
    return float(os.environ.get("R7_SCORE_BETA", "0") or 0)


def noise_aware_kw() -> dict:
    """exp 060: noise-aware Gumbel root in self-play (env R7_Z_LAMBDA, R7_Z_TAU; 0 = off). Only non-zero values are
    passed, so older r7core builds and the plain Gumbel self-play are unaffected."""
    import os
    kw = {}
    for env, key in (("R7_Z_LAMBDA", "z_lambda"), ("R7_Z_TAU", "z_tau")):
        x = float(os.environ.get(env, "0") or 0)
        if x != 0: kw[key] = x
    return kw


def eval_obs(fast, X: np.ndarray, legal_flat: np.ndarray, offs: np.ndarray, beta: float = 0.0):
    """FastNet on a batch of observations; priors = softmax over each position's legal moves (all positions at once).
    Returns (priors flat float32 aligned with legal_flat, values float32). beta > 0 (exp 051): value + beta *
    clip(score head, +-1.5), the search's utility."""
    if beta > 0:
        p, v, s = fast.trunk3(X)
        v = v + beta * np.clip(s, -SCORE_CLIP, SCORE_CLIP)
    else:
        p, v = fast.trunk(X)
    counts = np.diff(offs)
    rows = np.repeat(np.arange(len(counts)), counts)
    logits = np.einsum("ld,ld->l", fast.P2T[legal_flat], p[rows]) + fast.pb2[legal_flat]
    starts = offs[:-1]
    m = np.maximum.reduceat(logits, starts)
    e = np.exp(logits - m[rows])
    pri = e / np.add.reduceat(e, starts)[rows]
    return pri.astype(np.float32), v.astype(np.float32)


def run_games(fast, seeds: Sequence[int], sims: int, K: int, temp_moves: int = 30, value_mode: str = "mix",
              value_lambda: float = 0.5, batch: int = 16, c_puct: float = 1.0, alpha: float = 0.3, eps: float = 0.25,
              noise: bool = True, rules: str = "old"):
    """Play one game per seed; returns the raw per-game dicts of r7core.SelfPlay.results() (rules='full':
    r7core.FSelfPlay, the full rules with actions)."""
    import os
    import r7core
    cls = r7core.FSelfPlay if rules == "full" else r7core.SelfPlay
    beta = score_beta() if rules == "full" else 0.0
    if beta > 0:                                                   # exp 051: score head in the search
        sp = cls(list(seeds), sims, K, temp_moves, c_puct, alpha, eps, batch, value_mode, value_lambda, noise, score_beta=beta)
    elif rules == "full" and os.environ.get("R7_GUMBEL") == "1":    # exp 049: Gumbel root + completed-q policy targets
        zk = noise_aware_kw()                                         # exp 060: noise-aware root (R7_Z_LAMBDA, R7_Z_TAU)
        sp = cls(list(seeds), sims, K, temp_moves, c_puct, alpha, eps, batch, value_mode, value_lambda, noise, gumbel=True,
                 **zk)
    else:
        sp = cls(list(seeds), sims, K, temp_moves, c_puct, alpha, eps, batch, value_mode, value_lambda, noise)
    while True:
        req = sp.requests()
        if req is None:
            break
        obs, legal, offs = req
        priors, values = eval_obs(fast, obs, legal, offs, beta)
        sp.submit(priors, values)
    return sp.results()


def to_examples(game: dict, act_dim: int = ACTION_DIM):
    """One game dict -> [(state_enc, policy (act_dim,), value, mask (act_dim,) bool[, score])] like SelfPlayWorker
    (score = score difference after the round / 20, full rules only)."""
    ACTION_DIM = act_dim
    out = []
    obs, legal, off, pol, val = game["obs"], game["legal"], game["legal_off"], game["policy"], game["value"]
    sc = game.get("score")
    for i in range(len(val)):
        idx = legal[off[i]:off[i + 1]]
        policy = np.zeros(ACTION_DIM, dtype=np.float32)
        policy[idx] = pol[off[i]:off[i + 1]]
        mask = np.zeros(ACTION_DIM, dtype=bool)
        mask[idx] = True
        ex = (obs[i].copy(), policy, np.float32(val[i]), mask)
        out.append(ex + (np.float32(sc[i]),) if sc is not None else ex)
    return out


def generate_games(fast, seeds, sims, K, temp_moves=30, value_mode="mix", value_lambda=0.5, batch=16,
                   rules="old") -> List[list]:
    games = run_games(fast, seeds, sims, K, temp_moves, value_mode, value_lambda, batch, rules=rules)
    bad = sum(g["leaks"] for g in games)
    if bad:
        raise RuntimeError(f"{bad} hidden-information leak warnings in the Rust search")
    return [to_examples(g, 296 if rules == "full" else ACTION_DIM) for g in games]
