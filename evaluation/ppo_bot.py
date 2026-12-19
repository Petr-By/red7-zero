"""Bot that plays a PPO-trained policy (training/ppo.py) with no search: the most likely legal move."""
from __future__ import annotations
import numpy as np
import torch

from evaluation.bots import BaseBot
from neural.encoder import encode_state, action_to_index


def load_ppo(path):
    from training.ppo import PPONet
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = PPONet(hidden=ck.get("hidden", 256), blocks=ck.get("blocks", 4), obs_dim=ck.get("obs_dim", 208),
                 act_dim=ck.get("act_dim", 2500))
    net.load_state_dict(ck["model_state"]); net.eval()
    return net


class PPOBot(BaseBot):
    def __init__(self, net_or_path, sample: bool = False, seed: int = 0):
        self.net = load_ppo(net_or_path) if isinstance(net_or_path, str) else net_or_path
        self.sample, self.rng = sample, np.random.default_rng(seed)

    def choose_action(self, state, legal):
        if len(legal) == 1:
            return legal[0]
        x = torch.from_numpy(encode_state(state, state.current_player)).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.net(x)
        idx = [action_to_index(a) for a in legal]
        lo = logits[0, idx].numpy().astype(np.float64)
        if self.sample:
            p = np.exp(lo - lo.max()); p /= p.sum()
            return legal[int(self.rng.choice(len(legal), p=p))]
        return legal[int(np.argmax(lo))]

    def name(self):
        return "PPO"


class RawPolicyBot(BaseBot):
    """AlphaZero network WITHOUT search: plays the most likely legal move of its policy head (`az-raw:<ckpt>`)."""

    def __init__(self, network):
        self.net = network.eval()

    def choose_action(self, state, legal):
        if len(legal) == 1:
            return legal[0]
        x = torch.from_numpy(encode_state(state, state.current_player)).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.net(x)
        idx = [action_to_index(a) for a in legal]
        return legal[int(np.argmax(logits[0, idx].numpy()))]

    def name(self):
        return "AZ-raw"


class FastPPO:
    """Numpy forward pass of PPONet for the search (one position at a time; policy only over legal moves)."""

    def __init__(self, net):
        sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in net.state_dict().items()}
        self.W, self.b = sd["inp.weight"], sd["inp.bias"]
        self.blocks = []
        i = 0
        while f"blocks.{i}.fc1.weight" in sd:
            g = lambda n: sd[f"blocks.{i}.{n}"]
            self.blocks.append((g("ln.weight"), g("ln.bias"), g("fc1.weight"), g("fc1.bias"), g("fc2.weight"), g("fc2.bias")))
            i += 1
        self.lnw, self.lnb = sd["ln.weight"], sd["ln.bias"]
        self.p1w, self.p1b, self.p2w, self.p2b = sd["pi.0.weight"], sd["pi.0.bias"], sd["pi.2.weight"], sd["pi.2.bias"]
        self.v1w, self.v1b, self.v2w, self.v2b = sd["v.0.weight"], sd["v.0.bias"], sd["v.2.weight"], sd["v.2.bias"]

    @staticmethod
    def _ln(x, w, b, eps=1e-5):
        m = x.mean(); v = ((x - m) ** 2).mean()
        return (x - m) / np.sqrt(v + eps) * w + b

    def __call__(self, obs, legal):
        h = self.W @ obs + self.b
        for lw, lb, w1, b1, w2, b2 in self.blocks:
            h = h + w2 @ np.maximum(w1 @ np.maximum(self._ln(h, lw, lb), 0) + b1, 0) + b2
        h = np.maximum(self._ln(h, self.lnw, self.lnb), 0)
        p = np.maximum(self.p1w @ h + self.p1b, 0)
        idx = np.asarray(legal, dtype=np.int64)
        lg = self.p2w[idx] @ p + self.p2b[idx]
        e = np.exp(lg - lg.max())
        v = float((self.v2w @ np.maximum(self.v1w @ h + self.v1b, 0) + self.v2b)[0])
        return e / e.sum(), v


class PPOSearchBot(BaseBot):
    """PPO policy + value inside the SAME honest Rust search as the AlphaZero bot (`ppo-search:<ckpt>:<sims>:<K>`).

    Value conversion: the PPO value predicts the reward still to come, (1 - lam) * (phi_final - phi_now) + lam * result,
    while the search's terminal values (and AlphaZero's value) are on the scale of the total score difference
    phi = tanh(score difference / 20). So the leaf value passed to the search is V_ppo + (1 - lam) * phi_now, with
    phi_now from the scores in the observation (lam = the run's --lam, 0.25). `shift=False` passes V_ppo unchanged."""

    def __init__(self, path, num_simulations=200, num_determinizations=4, c_puct=1.0, seed=0, lam=0.25, shift=True):
        import r7core
        self.f, self.lam, self.shift = FastPPO(load_ppo(path)), lam, shift
        self.sims, self.K = num_simulations, num_determinizations
        self.searcher = r7core.Searcher(sims=num_simulations, k=num_determinizations, c_puct=c_puct, temp=0.0,
                                        noise=False, seed=int(seed or 0))

    def _eval1(self, obs, legal):
        p, v = self.f(obs.astype(np.float64), legal)
        if self.shift:
            v += (1 - self.lam) * np.tanh((obs[203] - obs[204]) * 40.0 / 20.0)
        return p.astype(np.float32), float(np.clip(v, -1.0, 1.0))

    def choose_action(self, state, legal):
        from evaluation.rust_bots import to_rust
        from neural.encoder import index_to_action
        if len(legal) == 1:
            return legal[0]
        obs, lg = self.searcher.begin(to_rust(state))
        while True:
            pri, val = self._eval1(np.asarray(obs), lg)
            nxt = self.searcher.answer(pri, val)
            if nxt is None:
                break
            obs, lg = nxt
        idx, pol, leaks = self.searcher.result()
        if leaks:
            raise RuntimeError("hidden-information leak warning in the Rust search")
        return index_to_action(int(idx[int(np.argmax(pol))]))

    def name(self):
        return f"PPOSearch(n={self.sims},K={self.K})"
