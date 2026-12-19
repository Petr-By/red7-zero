"""Speed benchmark: how fast can THIS machine do Red7 AlphaZero work?  (~1-2 min)
Usage (from red7/):  python scripts/bench_selfplay.py [--out experiments/003-mac-benchmark/bench.json]
Measures: network speed (cpu / mps), one real self-play game with the current search, one training step,
then extrapolates games/hour. Nothing is trained or saved except the json."""
import argparse, json, os, platform, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from game.engine import new_game, new_round, step
from game.actions import legal_actions
from neural.network import Red7Net
from neural.encoder import encode_state, index_to_action, ACTION_DIM, OBS_DIM
from mcts.search import MCTSSearch
from training.trainer import compute_loss

ap = argparse.ArgumentParser()
ap.add_argument("--sims", type=int, default=50); ap.add_argument("--games", type=int, default=8)
ap.add_argument("--out", default="experiments/003-mac-benchmark/bench.json")
a = ap.parse_args()
R = dict(platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
         torch=torch.__version__, cpu_count=os.cpu_count(), mps=bool(torch.backends.mps.is_available()),
         cuda=bool(torch.cuda.is_available()), sims=a.sims)
print(R, flush=True)
torch.manual_seed(0); random.seed(0); np.random.seed(0)
net = Red7Net(); R["params"] = sum(p.numel() for p in net.parameters())
print(f"network parameters: {R['params']:,}", flush=True)
devices = ["cpu"] + (["mps"] if R["mps"] else []) + (["cuda"] if R["cuda"] else [])

def sync(d):
    if d == "mps": torch.mps.synchronize()
    elif d == "cuda": torch.cuda.synchronize()

# 1) network forward speed
R["forward_ms"] = {}
for d in devices:
    n = Red7Net().to(d).eval()
    for bs in (1, 64, 512):
        x = torch.randn(bs, OBS_DIM, device=d)
        with torch.no_grad():
            for _ in range(5): n(x)
            sync(d); t = time.time(); reps = 50 if bs < 512 else 20
            for _ in range(reps): n(x)
            sync(d)
        ms = (time.time() - t) / reps * 1000
        R["forward_ms"][f"{d}_bs{bs}"] = round(ms, 3)
        print(f"forward {d:4s} batch {bs:3d}: {ms:7.2f} ms  ({ms/bs*1000:7.1f} us/position)", flush=True)

# 2) training step (forward+backward+Adam), batch 256
R["train_step_ms"] = {}
for d in devices:
    n = Red7Net().to(d).train(); opt = torch.optim.Adam(n.parameters(), 1e-3)
    B = 256
    x = torch.randn(B, OBS_DIM, device=d)
    mask = torch.rand(B, ACTION_DIM, device=d) < 0.02; mask[:, 0] = True
    pt = torch.rand(B, ACTION_DIM, device=d) * mask; pt = pt / pt.sum(1, keepdim=True)
    vt = torch.sign(torch.randn(B, device=d))
    for i in range(23):
        if i == 3: sync(d); t = time.time()
        lg, v = n(x); loss, _, _ = compute_loss(lg, v, pt, vt, mask)
        opt.zero_grad(); loss.backward(); opt.step()
    sync(d); ms = (time.time() - t) / 20 * 1000
    R["train_step_ms"][d] = round(ms, 2); print(f"train step {d:4s} batch 256: {ms:7.1f} ms", flush=True)

# 3) real self-play games with the repo's current search (single process, cpu net)
net.eval(); secs, positions, sims_total = [], [], 0
for g in range(a.games):
    t = time.time(); state = new_game(seed=g); rng = random.Random(g); pos = 0
    while not state.game_over:
        while not state.round_over:
            pol = MCTSSearch(net, num_simulations=a.sims, temperature=1.0).search(state, add_noise=True)
            state = step(state, index_to_action(int(np.random.choice(ACTION_DIM, p=pol)))); pos += 1
        if not state.game_over: state = new_round(existing_state=state, seed=rng.randint(0, 2**32))
    secs.append(time.time() - t); positions.append(pos)
    print(f"self-play game {g+1}/{a.games}: {secs[-1]:.1f} s, {pos} moves, {secs[-1]/pos*1000:.0f} ms/move", flush=True)
sp = sum(secs) / len(secs); R["selfplay_s_per_game"] = round(sp, 1); R["moves_per_game"] = round(sum(positions) / len(positions), 1)
cores = max(1, (os.cpu_count() or 2) - 2)
R["est_games_per_hour_1proc"] = round(3600 / sp); R["est_games_per_hour_parallel"] = round(3600 / sp * cores); R["workers_assumed"] = cores
print(f"\nEstimate at {a.sims} sims/move: {R['est_games_per_hour_1proc']} games/h on 1 process, "
      f"~{R['est_games_per_hour_parallel']} games/h with {cores} workers", flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(R, open(a.out, "w"), indent=2)
print("saved", a.out)
