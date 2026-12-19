"""Proximal Policy Optimization (PPO) self-play for Red7: a model-free baseline with NO tree search.

The agent sees exactly what the AlphaZero network sees (208 numbers, no hidden cards), outputs a policy over the
2,500 move slots and a value, and plays every move by sampling from its policy. Both seats are played by the current
policy (self-play against itself). Games run in lockstep on the Rust game core (r7core); only dealing the next round
is done here in Python, because r7core does not expose it (same rules as r7core/src/game.rs new_round).

Rewards (per player, credited to that player's most recent move):
  reward_mode 'game'  : +1 / -1 when the game ends.
  reward_mode 'shaped': at every round end (1 - lam) * (phi_after - phi_before), phi = tanh(score difference / 20),
                        plus lam * (+1 / -1) at game end. The round terms add up to (1 - lam) * (phi(final scores) -
                        phi(scores at the player's first move)), and that start value is 0 unless a round ended
                        before the player moved; so a game's total reward is the AlphaZero 'mix' value target of its
                        last round (potential-based shaping: it does not change which policy is best).
Advantages: generalized advantage estimation on each player's own sequence of decisions.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import r7core

OBS_DIM, ACTION_DIM, NC, REF_CARD = 208, 2500, 49, 48


# ----------------------------------------------------------------------------------------------- game helpers
def deal_round(rng: np.random.Generator, scores=(0, 0), piles=(0, 0)):
    """Start a round (r7core new_round): returns an RState, or None if fewer than 16 cards are left to deal."""
    scored = piles[0] | piles[1]
    deck = [c for c in range(NC) if not (scored >> c) & 1]
    if len(deck) < 16:
        return None
    deck = list(rng.permutation(deck))
    h0 = sum(1 << int(c) for c in deck[0:7]); h1 = sum(1 << int(c) for c in deck[7:14])
    p0, p1 = 1 << int(deck[14]), 1 << int(deck[15])
    cur = 1 if deck[14] > deck[15] else 0
    return r7core.RState([h0, h1], [p0, p1], list(piles), REF_CARD, 0, [int(c) for c in deck[16:]],
                         [True, True], cur, list(scores))


class OldRules:
    """Advanced draw only, no actions (exp 000-028): r7core.RState, 208 inputs, 2,500 move slots."""
    name, obs_dim, act_dim = "old", 208, 2500

    def new_game(self, rng): return deal_round(rng)
    def cur(self, s): return s.parts()[7]
    def scores(self, s): return tuple(s.parts()[8])

    def after_step(self, ns, rng):
        """-> (round_over, game_over, winner, next state or None)"""
        p = ns.parts()
        if not p[9]: return False, False, -1, ns
        if p[10]: return True, True, p[11], None
        nr = deal_round(rng, tuple(p[8]), tuple(p[2]))
        if nr is None:
            after = p[8]; return True, True, (0 if after[0] > after[1] else (1 if after[1] > after[0] else -1)), None
        return True, False, -1, nr


class FullRules:
    """Full rules: r7core.FGame, 458 inputs, 296 move slots, several decisions per turn."""
    name, obs_dim, act_dim = "full", 458, 296

    def new_game(self, rng): return r7core.FGame.new_game(int(rng.integers(1 << 62)))
    def cur(self, s): return s.cur
    def scores(self, s): return s.scores

    def after_step(self, ns, rng):
        if not ns.round_over: return False, False, -1, ns
        if ns.game_over: return True, True, ns.game_winner, None
        nr = ns.next_round(int(rng.integers(1 << 62)))
        if nr.game_over: return True, True, nr.game_winner, None
        return True, False, -1, nr


RULESETS = {"old": OldRules, "full": FullRules}


def phi(scores, pov):
    return math.tanh((scores[pov] - scores[1 - pov]) / 20.0)


# ------------------------------------------------------------------------------------------------- network
class Block(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.ln, self.fc1, self.fc2 = nn.LayerNorm(h), nn.Linear(h, h), nn.Linear(h, h)

    def forward(self, x):
        return x + self.fc2(F.relu(self.fc1(F.relu(self.ln(x)))))


class PPONet(nn.Module):
    """Same input and policy slots as Red7Net, but LayerNorm instead of BatchNorm (PPO trains on shifting batches)
    and an unbounded value head (returns can leave [-1, 1] slightly with shaped rewards)."""

    def __init__(self, hidden: int = 256, blocks: int = 4, obs_dim: int = OBS_DIM, act_dim: int = ACTION_DIM):
        super().__init__()
        self.inp = nn.Linear(obs_dim, hidden)
        self.blocks = nn.Sequential(*[Block(hidden) for _ in range(blocks)])
        self.ln = nn.LayerNorm(hidden)
        self.pi = nn.Sequential(nn.Linear(hidden, 256), nn.ReLU(), nn.Linear(256, act_dim))
        self.v = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.pi[2].weight); nn.init.zeros_(self.pi[2].bias)   # start uniform over legal moves

    def forward(self, x):
        h = F.relu(self.ln(self.blocks(self.inp(x))))
        return self.pi(h), self.v(h).squeeze(-1)


def masked_logits(logits, mask):
    return logits.masked_fill(~mask, -1e9)


# ------------------------------------------------------------------------------------------------- rollout
@dataclass
class Batch:
    obs: List[np.ndarray] = field(default_factory=list)
    mask: List[np.ndarray] = field(default_factory=list)
    act: List[int] = field(default_factory=list)
    logp: List[float] = field(default_factory=list)
    val: List[float] = field(default_factory=list)
    rew: List[float] = field(default_factory=list)
    nxt: List[int] = field(default_factory=list)      # index of this player's next decision, -1 = none (game over)


class VecGames:
    """N games advanced in lockstep; every live env has exactly one player to move.

    collect() plays until at least `decisions` decisions are stored, then stops dealing new games and finishes the
    running ones, so every stored decision belongs to a complete game (no truncated returns)."""

    def __init__(self, n: int, seed: int, reward_mode: str = "shaped", lam: float = 0.25, rules: str = "old"):
        assert reward_mode in ("shaped", "game")
        self.n, self.rng, self.mode, self.lam = n, np.random.default_rng(seed), reward_mode, lam
        self.g = RULESETS[rules]()

    def _end_game(self, i, b: Batch, winner):
        for p in (0, 1):
            j = self.last[i][p]
            if j >= 0:
                w = 1.0 if winner == p else (-1.0 if winner == 1 - p else 0.0)
                b.rew[j] += w if self.mode == "game" else self.lam * w
                b.nxt[j] = -1
        self.results.append((int(winner), self.moves[i]))
        if self.draining:
            self.states[i] = None
        else:
            self.states[i], self.last[i], self.moves[i], self.base[i] = self.g.new_game(self.rng), [-1, -1], 0, [None, None]
            self.seat[i] = int(self.rng.integers(2))

    def collect(self, net: PPONet, decisions: int, greedy: bool = False, opponent=None) -> Batch:
        """opponent=None: self-play (both seats = net, both stored). opponent = a frozen torch module returning
        (logits, value) on the same 208-number input: it plays one seat (random per game, argmax over legal moves) and
        only the learner's decisions are stored (exploiter / best-response training). self.learner_wins counts games."""
        b = Batch()
        n = self.n
        g = self.g
        self.states = [g.new_game(self.rng) for _ in range(n)]
        self.last = [[-1, -1] for _ in range(n)]
        self.moves = [0] * n
        self.base = [[None, None] for _ in range(n)]     # each player's shaping baseline phi (set at its first move)
        self.seat = [int(self.rng.integers(2)) for _ in range(n)]
        self.results, self.draining, self.learner_wins = [], False, 0
        obs = np.zeros((n, g.obs_dim), np.float32)
        mask = np.zeros((n, g.act_dim), bool)
        while True:
            live = [i for i in range(n) if self.states[i] is not None]
            if not live:
                return b
            curs = {}
            for r, i in enumerate(live):
                s = self.states[i]
                cur = g.cur(s); curs[i] = cur
                obs[r] = s.obs(cur)
                mask[r] = False; mask[r, s.legal()] = True
            rows = list(range(len(live)))
            learn = [r for r in rows if opponent is None or curs[live[r]] == self.seat[live[r]]]
            opp = [r for r in rows if opponent is not None and curs[live[r]] != self.seat[live[r]]]
            acts = {}
            with torch.no_grad():
                if learn:
                    lo, v = net(torch.from_numpy(obs[learn]))
                    lo = masked_logits(lo, torch.from_numpy(mask[learn]))
                    if greedy:
                        a = lo.argmax(-1); lp = torch.zeros(len(learn))
                    else:
                        dist = torch.distributions.Categorical(logits=lo); a = dist.sample(); lp = dist.log_prob(a)
                    for k, r in enumerate(learn):
                        acts[r] = (int(a[k]), float(lp[k]), float(v[k]), True)
                if opp:
                    lo, _ = opponent(torch.from_numpy(obs[opp]))
                    a = masked_logits(lo, torch.from_numpy(mask[opp])).argmax(-1)
                    for k, r in enumerate(opp):
                        acts[r] = (int(a[k]), 0.0, 0.0, False)
            for r, i in enumerate(live):
                s = self.states[i]
                act, lp, val, store = acts[r]
                cur = curs[i]
                if store:
                    if self.base[i][cur] is None: self.base[i][cur] = phi(g.scores(s), cur)
                    j = len(b.act)
                    prev = self.last[i][cur]
                    if prev >= 0: b.nxt[prev] = j
                    self.last[i][cur] = j
                    b.obs.append(obs[r].copy()); b.mask.append(np.flatnonzero(mask[r]).astype(np.int16))
                    b.act.append(act); b.logp.append(lp); b.val.append(val)
                    b.rew.append(0.0); b.nxt.append(-2)
                self.moves[i] += 1
                ns = s.step(act)
                rover, gover, w, nxt_state = g.after_step(ns, self.rng)
                if rover:                                  # round over
                    after = tuple(g.scores(ns))
                    if self.mode == "shaped":
                        for q in (0, 1):
                            jq = self.last[i][q]
                            if jq >= 0:
                                b.rew[jq] += (1 - self.lam) * (phi(after, q) - self.base[i][q])
                                self.base[i][q] = phi(after, q)
                    if gover:
                        self.learner_wins += int(w == self.seat[i])
                        self._end_game(i, b, w); continue
                    ns = nxt_state
                self.states[i] = ns
            if len(b.act) >= decisions:
                self.draining = True


# ----------------------------------------------------------------------------------------------- advantages
def advantages(b: Batch, gamma: float = 1.0, gae: float = 0.95):
    """Generalized advantage estimation along each player's own chain of decisions (nxt links)."""
    val = np.asarray(b.val, np.float64); rew = np.asarray(b.rew, np.float64); nxt = np.asarray(b.nxt)
    assert (nxt != -2).all(), "open decision chain"
    n = len(val); adv = np.zeros(n)
    for j in range(n - 1, -1, -1):                     # a decision's successor always has a larger index
        k = nxt[j]
        if k == -1:
            adv[j] = rew[j] - val[j]
        else:
            adv[j] = rew[j] + gamma * val[k] - val[j] + gamma * gae * adv[k]
    return adv, adv + val


def ppo_update(net, opt, b: Batch, idx, adv, ret, epochs=4, minibatch=2048, clip=0.2, vcoef=0.5, ent=0.01, target_kl=0.0):
    """target_kl > 0: stop the remaining epochs once an epoch's mean KL to the old policy exceeds 1.5 x target_kl."""
    obs = torch.from_numpy(np.stack([b.obs[j] for j in idx]))
    ms = [b.mask[j] for j in idx]
    rows = np.repeat(np.arange(len(ms)), [len(m) for m in ms]); cols = np.concatenate(ms).astype(np.int64)
    act_dim = net.pi[2].out_features
    mask = torch.zeros((len(idx), act_dim), dtype=torch.bool); mask[torch.from_numpy(rows), torch.from_numpy(cols)] = True
    act = torch.tensor([b.act[j] for j in idx]); old = torch.tensor([b.logp[j] for j in idx])
    A = torch.tensor(adv, dtype=torch.float32); R = torch.tensor(ret, dtype=torch.float32)
    A = (A - A.mean()) / (A.std() + 1e-8)
    stats = dict(pl=0.0, vl=0.0, ent=0.0, kl=0.0, clipfrac=0.0, n=0)
    stats["epochs"] = 0
    for _ in range(epochs):
        stats["epochs"] += 1; ekl, en = 0.0, 0
        perm = torch.randperm(len(idx))
        for s in range(0, len(idx), minibatch):
            mb = perm[s:s + minibatch]
            lo, v = net(obs[mb])
            d = torch.distributions.Categorical(logits=masked_logits(lo, mask[mb]))
            lp = d.log_prob(act[mb]); ratio = torch.exp(lp - old[mb])
            pl = -torch.min(ratio * A[mb], torch.clamp(ratio, 1 - clip, 1 + clip) * A[mb]).mean()
            vl = F.mse_loss(v, R[mb])
            # entropy over legal moves only (masked slots have probability ~0)
            p = d.probs; e = -(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean()
            loss = pl + vcoef * vl - ent * e
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            with torch.no_grad():
                stats["pl"] += pl.item(); stats["vl"] += vl.item(); stats["ent"] += e.item()
                stats["kl"] += (old[mb] - lp).mean().item(); stats["clipfrac"] += ((ratio - 1).abs() > clip).float().mean().item()
                stats["n"] += 1; ekl += (old[mb] - lp).mean().item(); en += 1
        if target_kl > 0 and ekl / max(en, 1) > 1.5 * target_kl:
            break
    n = max(stats.pop("n"), 1); ep = stats.pop("epochs")
    out = {k: round(v / n, 4) for k, v in stats.items()}; out["epochs"] = ep
    return out
