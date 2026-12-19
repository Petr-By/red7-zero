#!/usr/bin/env python3
"""Do our agents discard to the canvas the way a careful human does? (user's hypothesis, 2026-10-17)

Expert heuristic: when changing the rule to colour C, every card of colour C gives the same rule, so play the LOWEST
card of colour C that still earns the draw (number > cards in your palette after this move's palette card); if none
of them draws, play the lowest card of colour C. If an agent follows it, its canvas plays reveal its hand: after a
drawing red 4, it holds no red between (palette size + 1) and 3.

For each canvas play (canvas only, or palette + canvas) by the agent, with the mover's hand BEFORE the move:
  drawing play (number > palette size m): violation = it held another colour-C card with number in (m, n)
  non-drawing play: violation = it held a lower colour-C card (or a colour-C card that would have drawn)
Both seats are played by the same agent, most likely move (as at test time).

  python experiments/028-belief-test/canvas_discard_check.py --agent ppo:<ckpt> --games 2000
"""
import argparse, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
import torch

NC = 49
num = lambda c: c // 7 + 1
col = lambda c: c % 7


def load(spec):
    kind, path = spec.split(":", 1)
    if kind == "ppo":
        from evaluation.ppo_bot import load_ppo
        return load_ppo(path).eval()
    from neural.network import net_from_state
    return net_from_state(torch.load(path, map_location="cpu", weights_only=False)["model_state"]).eval()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--agent", required=True); ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--envs", type=int, default=128); ap.add_argument("--eps", type=float, default=0.15); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from training.ppo import deal_round, masked_logits
    net = load(a.agent); torch.set_num_threads(2); rng = np.random.default_rng(a.seed)
    states = [deal_round(rng) for _ in range(a.envs)]
    done = 0
    excl = [[0, 0] for _ in range(a.envs)]                 # per env, per player: cards that player's canvas plays rule out
    eps = a.eps
    ce_rule = ce_unif = 0.0; ncards = 0; hits_rule = hits_unif = 0.0; npos = 0; nexcl = 0
    st = dict(draw_plays=0, draw_viol=0, draw_could_viol=0, nodraw_plays=0, nodraw_viol=0, nodraw_missed_draw=0, nodraw_could=0)
    while done < a.games:
        obs = np.zeros((a.envs, 208), np.float32); mask = np.zeros((a.envs, 2500), bool)
        for i, s in enumerate(states):
            obs[i] = s.obs(s.parts()[7]); mask[i, s.legal()] = True
        with torch.no_grad():
            lo, _ = net(torch.from_numpy(obs))
            act = masked_logits(lo, torch.from_numpy(mask)).argmax(-1).numpy()
        for i, s in enumerate(states):
            aa = int(act[i]); p = s.parts(); cur = p[7]; hand = p[0][cur]; pal = p[1][cur]
            # --- observer = player to move: rule-based belief about the opponent's hand vs the uniform guess
            opp = 1 - cur; oh = p[0][opp]; k = bin(oh).count("1")
            seen = p[0][cur] | p[1][0] | p[1][1] | p[4] | p[2][0] | p[2][1]
            U = [c for c in range(NC) if not (seen >> c) & 1]
            if k and mask[i].sum() > 1:
                ex = [c for c in U if (excl[i][opp] >> c) & 1]
                rest = len(U) - len(ex)
                pr_ex = eps * k / len(U)
                pr_rest = (k - pr_ex * len(ex)) / max(rest, 1)
                pu = k / len(U)
                order = sorted(U, key=lambda c: -(pr_ex if (excl[i][opp] >> c) & 1 else pr_rest) + 1e-9 * rng.random())
                hits_rule += sum((oh >> c) & 1 for c in order[:k]) / k
                hits_unif += sum((oh >> c) & 1 for c in list(rng.permutation(U))[:k]) / k
                for c in U:
                    y = (oh >> c) & 1
                    q = pr_ex if (excl[i][opp] >> c) & 1 else pr_rest
                    q = min(max(q, 1e-6), 1 - 1e-6)
                    ce_rule += -(y * np.log2(q) + (1 - y) * np.log2(1 - q))
                    ce_unif += -(y * np.log2(pu) + (1 - y) * np.log2(1 - pu))
                ncards += len(U); npos += 1; nexcl += len(ex)
            if aa >= 50:                                           # canvas play (with or without a palette card)
                if aa < 99: pc, cc = None, aa - 50
                else: o = aa - 99; pc, cc = o // 49, o % 49
                m = bin(pal).count("1") + (1 if pc is not None else 0)
                n, C = num(cc), col(cc)
                same = [c for c in range(NC) if (hand >> c) & 1 and c != cc and c != pc and col(c) == C]
                rng_ex = [c for c in range(NC) if col(c) == C and c != cc and c != pc and
                          ((n > m and m < num(c) < n) or (n <= m and (num(c) < n or num(c) > m)))]
                excl[i][cur] = (excl[i][cur] | sum(1 << c for c in rng_ex))
                if n > m:
                    st["draw_plays"] += 1
                    st["draw_could_viol"] += int(len(same) > 0)
                    st["draw_viol"] += int(any(m < num(c) < n for c in same))
                else:
                    st["nodraw_plays"] += 1
                    st["nodraw_could"] += int(len(same) > 0)
                    st["nodraw_missed_draw"] += int(any(num(c) > m for c in same))
                    st["nodraw_viol"] += int(any(num(c) < n for c in same))
            ns = s.step(aa); q = ns.parts()
            if q[9]:
                excl[i] = [0, 0]
                nr = None if q[10] else deal_round(rng, tuple(q[8]), tuple(q[2]))
                if nr is None:
                    done += 1; nr = deal_round(rng)
                ns = nr
            states[i] = ns
    d, nd = st["draw_plays"], st["nodraw_plays"]
    print(f"{a.agent.split('/')[0]}  games {done}")
    print(f"  drawing canvas plays {d}: held a LOWER same-colour card that would also draw in {st['draw_viol']} "
          f"= {st['draw_viol']/max(d,1):.1%} (had any other same-colour card: {st['draw_could_viol']/max(d,1):.1%})")
    print(f"  non-drawing canvas plays {nd}: a same-colour card that WOULD have drawn was in hand in {st['nodraw_missed_draw']} "
          f"= {st['nodraw_missed_draw']/max(nd,1):.1%}; a lower same-colour card in {st['nodraw_viol']/max(nd,1):.1%} "
          f"(had any other same-colour card: {st['nodraw_could']/max(nd,1):.1%})")
    print(f"  rule-based belief (excluded cards at {eps} x uniform): cross-entropy per unseen card {ce_rule/ncards:.4f} vs "
          f"uniform {ce_unif/ncards:.4f} = {1 - ce_rule/ce_unif:.1%} reduction; top-k hit {hits_rule/npos:.1%} vs uniform "
          f"{hits_unif/npos:.1%}; excluded unseen cards per position {nexcl/npos:.2f} of {ncards/npos:.1f}")


if __name__ == "__main__":
    main()
