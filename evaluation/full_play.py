"""Games and bots on the full-rules engine (r7core.FGame, docs/RULES_FULL.md).

Bot specs (make_fbot):
  random                          uniform legal move (never forfeits while anything else is legal)
  rollout:<sims>:<K>              honest tree search, no network: K guessed worlds, random playouts to round end
  ppo:<ckpt>                      PPO policy (full-rules checkpoint), most likely move, no search
  ppo-search:<ckpt>:<sims>:<K>    PPO net inside the honest search
  az:<ckpt>                       AlphaZero net (Red7Net, 409 inputs (311 for older nets) / 296 moves), raw policy, no search
  az-search:<ckpt>:<sims>:<K>     AlphaZero net inside the honest search
  azw:<ckpt>:<sims>:<K>:<exact>:<rank>  alternative final move choices: exact 1/0 (FSearcher exact), rank q = value
                                  averaged over deals among moves with >= 5% of the visits (exp 039),
                                  v = most visits; rank vp = most visits + late-round pass check
                                  (evaluation/pass_check.py, exp 040)
  azm:<ckpt>:<sims>:<K>:<exact>:<rank>  same with min-max rescaled values in the search (exp 043)
  azg-search:<ckpt>:<sims>:<K>    az-search with the Gumbel root (exp 049): candidates by Gumbel-Top-k, sequential
                                  halving, move by logit + sigma(q)
  azgc-search:<ckpt>:<sims>:<K>:<c_scale>[:<m>]  azg-search with the weight of the search values in sigma(q) set
                                  to c_scale (default 1.0 in r7core; exp 056) and m root candidates (default 16; exp 057)
  azgz-search:<ckpt>:<sims>:<K>:<lambda>[:<tau>]  azg-search with the noise-aware final choice: score = logit + lambda
                                  * z, z = value difference to the best move / its standard error across the deals (exp
                                  058); tau > 0: z shrunk by tau / sqrt(tau^2 + se^2) (exp 059)
  azgzp-search:<ckpt>:<sims>:<K>:<lambda>:<frac>  MEASUREMENT ONLY (exp 068): azgz-search that also knows the
                                  opponent's cards in a per-game random set S (each card id with probability frac;
                                  frac >= 1 = the whole hand); deck and other cards re-dealt honestly
  azgzx-search:<ckpt>:<sims>:<K>:<lambda>  MEASUREMENT ONLY (exp 068): azgz-search on the true state (sees everything)
  azs-search:<ckpt>:<sims>:<K>[:beta]  az-search with the exp 051 score head: the search's value is
                                  value + beta * clip(score difference / 20, +-1.5) (beta default 1.0)
  azt-search:<ckpt>:<sims>:<K>    az-search whose search values finished rounds by the round table (exp 044; table from
                                  $R7_ROUND_TABLE or experiments/044-game-win-values/round_table.json)
Every bot: act(state: FGame) -> action index. Games: play_fgame(a, b, seed) -> (winner seat, scores, rounds).
"""
from __future__ import annotations
import math, random
import numpy as np
import r7core


class RandomF:
    def __init__(self, seed=0): self.rng = random.Random(seed)
    def act(self, s):
        lg = s.legal(); opts = [a for a in lg if a != 0] or lg
        return self.rng.choice(opts)


class RolloutF:
    def __init__(self, sims, k, seed=0):
        self.s = r7core.FSearcher(sims=sims, k=k, c_puct=1.0, temp=0.0, noise=False, seed=seed, rollout=True)
    def act(self, s):
        lg = s.legal()
        if len(lg) == 1: return lg[0]
        idx, pol, leaks = self.s.run_rollout(s)
        assert leaks == 0
        return int(idx[int(np.argmax(pol))])


class NetF:
    """Raw policy or search with a network. evalf(obs, legal) -> (priors over legal, value for the player to move)."""
    def __init__(self, evalf, sims=0, k=1, seed=0, table=False, gumbel=False, score_beta=0.0, c_scale=None,
                 gumbel_m=None, z_lambda=None, z_tau=None, peek_frac=None, redeal=None):
        self.evalf, self.sims, self.gumbel = evalf, sims, gumbel
        self.peek_frac, self.seed = peek_frac, seed                       # exp 068 (measurement only): peeking
        if sims:
            kw = dict(table=True) if table else {}    # older r7core builds have no table / gumbel / score options
            if gumbel: kw["gumbel"] = True
            if score_beta > 0: kw["score_beta"] = score_beta
            if c_scale is not None: kw["c_scale"] = float(c_scale)     # Gumbel root: weight of q in sigma(q) (exp 056)
            if gumbel_m is not None: kw["gumbel_m"] = int(gumbel_m)    # Gumbel root: number of root candidates (exp 057)
            if z_lambda is not None: kw["z_lambda"] = float(z_lambda)  # Gumbel root: noise-aware final choice (exp 058)
            if z_tau is not None: kw["z_tau"] = float(z_tau)           # noise-aware root: shrinkage of z (exp 059)
            if redeal is not None: kw["redeal"] = bool(redeal)         # exp 068: False = every world is the true state
            self.s = r7core.FSearcher(sims=sims, k=k, c_puct=1.0, temp=0.0, noise=False, seed=seed, **kw)

    def _peek_mask(self, s):
        """exp 068: the peek set S (49-bit card mask), fixed within a game, redrawn for every new game. Bots live for a
        whole h2h chunk (scripts/fgauntlet.py run_pair makes them once per chunk), so a new game is detected here: the
        score sum never decreases within a game and is 0 at the start of a new one. S's random draw is seeded by the
        bot seed, a game counter and the first state seen in the game (own hand + palettes), so it also differs
        between chunks. (Missed only if a game ends in its first round, ~never: S then carries over one game.)"""
        tot = int(s.scores[0]) + int(s.scores[1])
        if not hasattr(self, "_pk_sum") or tot < self._pk_sum:
            import hashlib
            self._pk_game = getattr(self, "_pk_game", -1) + 1
            fp = (self.seed, self._pk_game, sorted(s.hand(s.cur)), sorted(s.palette(0)), sorted(s.palette(1)))
            h = int(hashlib.md5(repr(fp).encode()).hexdigest()[:15], 16)
            if self.peek_frac >= 1: m = (1 << 49) - 1
            else:
                u = np.random.default_rng(h).random(49)
                m = sum(1 << c for c in range(49) if u[c] < self.peek_frac)
            self._pk_mask = m
        self._pk_sum = tot
        return self._pk_mask

    def act(self, s):
        if self.peek_frac is not None and self.sims:
            self.s.set_peek(self._peek_mask(s))                           # before the early return: sees every turn
        lg = s.legal()
        if len(lg) == 1: return lg[0]
        if not self.sims:
            p, _ = self.evalf(np.asarray(s.obs(s.cur)), lg)
            return int(lg[int(np.argmax(p))])
        obs, l2 = self.s.begin(s)
        while True:
            p, v = self.evalf(np.asarray(obs), l2)
            nxt = self.s.answer(p.astype(np.float32), float(v))
            if nxt is None: break
            obs, l2 = nxt
        idx, pol, leaks = self.s.result()
        assert leaks == 0
        if self.gumbel:
            return int(idx[self.s.chosen()])
        return int(idx[int(np.argmax(pol))])


def load_round_table(path=None):
    """Load the exp 044 round table into this process (r7core), once."""
    import json, os
    if getattr(load_round_table, "done", False): return
    path = path or os.environ.get("R7_ROUND_TABLE") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "044-game-win-values", "round_table.json")
    r7core.set_round_table([float(x) for x in json.load(open(path))["table"]])
    load_round_table.done = True


class WatchF:
    """Alternative final move choices (by value, pass check, min-max) with switchable search fixes, for A/B ladders."""
    def __init__(self, evalf, sims, k, exact, rank, seed=0, minmax=False):
        self.evalf, self.rank = evalf, rank
        kw = dict(minmax=True) if minmax else {}      # older r7core builds have no minmax option
        self.s = r7core.FSearcher(sims=sims, k=k, c_puct=1.0, temp=1.0, noise=False, seed=seed, exact=exact, **kw)

    def act(self, s):
        lg = s.legal()
        if len(lg) == 1: return lg[0]
        obs, l2 = self.s.begin(s)
        while True:
            p, v = self.evalf(np.asarray(obs), l2)
            nxt = self.s.answer(p.astype(np.float32), float(v))
            if nxt is None: break
            obs, l2 = nxt
        idx, pol, leaks = self.s.result()
        pol = np.asarray(pol, dtype=np.float64)
        if self.rank == "vp":
            from evaluation import pass_check as pc
            order = [int(i) for i in np.argsort(-pol)]
            a0 = int(idx[order[0]])
            q = np.asarray(self.s.values(), dtype=np.float64)
            if a0 != pc.PASS and pc.should_check(s, None if np.isnan(q[order[0]]) else float(q[order[0]])):
                cands = [int(idx[i]) for i in order if int(idx[i]) != pc.PASS][:2]
                self.n_check = getattr(self, "n_check", 0) + 1
                self.seed_pc = getattr(self, "seed_pc", 0) + 1
                if pc.pass_check(s, cands, self.evalf, seed=self.seed_pc)["recommend_pass"]:
                    self.n_pass = getattr(self, "n_pass", 0) + 1
                    return pc.PASS
            return a0
        if self.rank == "q":
            q = np.asarray(self.s.values(), dtype=np.float64)
            ok = (pol >= 0.05) & ~np.isnan(q)
            order = sorted(range(len(idx)), key=lambda i: (0, -q[i]) if ok[i] else (1, -pol[i]))
            return int(idx[order[0]])
        return int(idx[int(np.argmax(pol))])


def ppo_eval(path, lam=0.25):
    from evaluation.ppo_bot import FastPPO, load_ppo
    f = FastPPO(load_ppo(path))
    n_in = f.W.shape[1]                         # nets trained on 311 inputs read the first 311 of the 409
    def ev(obs, legal):
        p, v = f(obs[:n_in].astype(np.float64), legal)
        v += (1 - lam) * math.tanh((obs[203] - obs[204]) * 40.0 / 20.0)     # to the search's score-difference scale
        return p, max(-1.0, min(1.0, v))
    return ev


def az_eval(path, score_beta=0.0):
    """score_beta > 0 (exp 051, net with a score head): value + beta * clip(score, +-1.5), the search's utility."""
    import torch
    from neural.network import net_from_state
    from neural.fast_net import FastNet
    f = FastNet(net_from_state(torch.load(path, map_location="cpu", weights_only=False)["model_state"]))
    n_in = f.W0.shape[0]                        # nets trained on 311 inputs read the first 311 of the 409
    if score_beta > 0 and not f.has_score:
        raise ValueError(f"{path} has no score head")
    def ev(obs, legal):
        if score_beta > 0:
            p, v, s = f.trunk3(obs[None, :n_in].astype(np.float32))
            v = v + score_beta * np.clip(s, -1.5, 1.5)
        else:
            p, v = f.trunk(obs[None, :n_in].astype(np.float32))
        idx = np.asarray(legal, dtype=np.int64)
        lg = f.P2T[idx] @ p[0] + f.pb2[idx]
        e = np.exp(lg - lg.max())
        return e / e.sum(), float(v[0])
    return ev


def card_bonus_eval(ev, gamma):
    """exp 073 (probe only): the network value for the player to move plus gamma per card of hand-size lead
    (obs[205], obs[206] = own and opponent hand size / 7), clipped to [-1, 1]. Priors unchanged."""
    def f(obs, legal):
        p, v = ev(obs, legal)
        v = v + gamma * 7.0 * (float(obs[205]) - float(obs[206]))
        return p, max(-1.0, min(1.0, v))
    return f


def make_fbot(spec, seed=0):
    kind, *r = spec.split(":")
    if kind == "random": return RandomF(seed)
    if kind == "rollout": return RolloutF(int(r[0]), int(r[1]), seed)
    if kind == "ppo": return NetF(ppo_eval(r[0]))
    if kind == "ppo-search": return NetF(ppo_eval(r[0]), int(r[1]), int(r[2]), seed)
    if kind == "az": return NetF(az_eval(r[0]))
    if kind == "az-search": return NetF(az_eval(r[0]), int(r[1]), int(r[2]), seed)
    if kind == "azg-search": return NetF(az_eval(r[0]), int(r[1]), int(r[2]), seed, gumbel=True)
    if kind == "azgc-search": return NetF(az_eval(r[0]), int(r[1]), int(r[2]), seed, gumbel=True, c_scale=float(r[3]),
                                          gumbel_m=int(r[4]) if len(r) > 4 else None)
    if kind == "azgzp-search":                  # exp 068 (measurement only): peeks at the opponent cards in S
        return NetF(az_eval(r[0]), int(r[1]), int(r[2]), seed, gumbel=True, z_lambda=float(r[3]), peek_frac=float(r[4]))
    if kind == "azgzc-search":                  # exp 073 (probe only): leaf value + gamma per card of hand-size lead
        return NetF(card_bonus_eval(az_eval(r[0]), float(r[4])), int(r[1]), int(r[2]), seed, gumbel=True, z_lambda=float(r[3]))
    if kind == "azgzx-search":                  # exp 068 (measurement only): sees everything (no re-deal)
        return NetF(az_eval(r[0]), int(r[1]), int(r[2]), seed, gumbel=True, z_lambda=float(r[3]), redeal=False)
    if kind == "azgz-search": return NetF(az_eval(r[0]), int(r[1]), int(r[2]), seed, gumbel=True, z_lambda=float(r[3]),
                                          z_tau=float(r[4]) if len(r) > 4 else None)
    if kind == "azs-search":
        b = float(r[3]) if len(r) > 3 else 1.0
        return NetF(az_eval(r[0], b), int(r[1]), int(r[2]), seed, score_beta=b)
    if kind == "azt-search":
        load_round_table()
        return NetF(az_eval(r[0]), int(r[1]), int(r[2]), seed, table=True)
    if kind == "azw": return WatchF(az_eval(r[0]), int(r[1]), int(r[2]), r[3] == "1", r[4], seed)
    if kind == "azm": return WatchF(az_eval(r[0]), int(r[1]), int(r[2]), r[3] == "1", r[4], seed, minmax=True)
    raise ValueError(spec)


def play_fgame(bot0, bot1, seed):
    rng = random.Random(seed)
    s = r7core.FGame.new_game(seed)
    bots, rounds = (bot0, bot1), 0
    while not s.game_over:
        rounds += 1
        while not s.round_over:
            s = s.step(bots[s.cur].act(s))
        if not s.game_over:
            s = s.next_round(rng.randrange(1 << 62))
    return s.game_winner, s.scores, rounds


def cache_nets():
    """Load each checkpoint once per process: wrap az_eval with a cache (make_fbot looks it up here)."""
    global az_eval
    if getattr(az_eval, "_cached", False): return
    orig, cache = az_eval, {}
    def cached(path, score_beta=0.0):
        if (path, score_beta) not in cache: cache[(path, score_beta)] = orig(path, score_beta)
        return cache[(path, score_beta)]
    cached._cached = True
    az_eval = cached
