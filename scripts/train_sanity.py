"""
Quick sanity-check training run.
Tracks win rate vs RandomBot every EVAL_EVERY iterations.
"""
import sys, random
import numpy as np
import torch
import torch.optim as optim

from game.engine import new_game, new_round, step
from game.actions import legal_actions
from neural.network import Red7Net
from neural.encoder import encode_state, action_to_index, legal_action_mask, index_to_action, ACTION_DIM
from mcts.search import MCTSSearch
from training.replay_buffer import ReplayBuffer
from training.trainer import Trainer
from evaluation.bots import RandomBot, AlphaZeroBot
from evaluation.tournament import match

def log(msg):
    print(msg, flush=True)

# ── Config ─────────────────────────────────────────────────────────────────
MCTS_SIMS      = 50
GAMES_PER_ITER = 5
GRAD_STEPS     = 100
ITERATIONS     = 15
EVAL_EVERY     = 3
EVAL_GAMES     = 50
TEMP_THRESHOLD = 30
BATCH_SIZE     = 64

# ── Init ───────────────────────────────────────────────────────────────────
net       = Red7Net()
optimizer = optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
buf       = ReplayBuffer(max_size=50_000)
trainer   = Trainer(net, optimizer, scheduler=None, replay_buffer=buf,
                    batch_size=BATCH_SIZE, log_dir='logs', checkpoint_dir='checkpoints')
random_bot = RandomBot(seed=0)

# ── Helpers ────────────────────────────────────────────────────────────────
def run_self_play_game(net, seed=None):
    state      = new_game(seed=seed)
    history    = []
    move_count = 0
    rng        = random.Random(seed)

    while not state.game_over:
        while not state.round_over:
            pov    = state.current_player
            tau    = 1.0 if move_count < TEMP_THRESHOLD else 0.0
            mcts   = MCTSSearch(net, num_simulations=MCTS_SIMS, temperature=tau)
            policy = mcts.search(state, add_noise=True)

            history.append((encode_state(state, pov), policy, pov,
                            legal_action_mask(state, pov)))

            idx   = int(np.random.choice(ACTION_DIM, p=policy))
            state = step(state, index_to_action(idx))
            move_count += 1

        if not state.game_over:
            state = new_round(existing_state=state, seed=rng.randint(0, 2**32))

    winner = state.game_winner
    return [(enc, pol, np.float32(1. if winner==pov else -1.), mask)
            for enc, pol, pov, mask in history]

def evaluate(net, n=EVAL_GAMES):
    az  = AlphaZeroBot(net, num_simulations=MCTS_SIMS)
    res = match(az, random_bot, num_games=n)
    return res['win_rate_a']

# ── Baseline ───────────────────────────────────────────────────────────────
log("Evaluating baseline (random weights)...")
baseline = evaluate(net)
log(f"  Baseline win rate vs RandomBot: {baseline*100:.1f}%")
log("")
log(f"{'Iter':>4}  {'SP games':>8}  {'Buf size':>8}  {'Loss':>8}  {'WR vs Random':>13}  {'Delta':>7}")
log("-" * 58)

# ── Training loop ──────────────────────────────────────────────────────────
total_games = 0
prev_wr     = baseline

for it in range(1, ITERATIONS + 1):

    # Self-play
    for g in range(GAMES_PER_ITER):
        log(f"  [iter {it}] self-play game {g+1}/{GAMES_PER_ITER}...")
        examples = run_self_play_game(net, seed=it * 100 + g)
        buf.add(examples)
        log(f"    -> {len(examples)} positions added  (buffer: {len(buf)})")
    total_games += GAMES_PER_ITER

    # Gradient steps
    log(f"  [iter {it}] training {GRAD_STEPS} steps...")
    last_loss = None
    for _ in range(GRAD_STEPS):
        m = trainer.train_step()
        if m:
            last_loss = m['loss']

    loss_str = f"{last_loss:.4f}" if last_loss else "   n/a"

    # Evaluate
    if it % EVAL_EVERY == 0 or it == ITERATIONS:
        log(f"  [iter {it}] evaluating ({EVAL_GAMES} games vs RandomBot)...")
        wr    = evaluate(net)
        delta = (wr - prev_wr) * 100
        sign  = "+" if delta >= 0 else ""
        log(f"{it:>4}  {total_games:>8}  {len(buf):>8}  {loss_str:>8}  {wr*100:>12.1f}%  {sign}{delta:.1f}%")
        prev_wr = wr
    else:
        log(f"{it:>4}  {total_games:>8}  {len(buf):>8}  {loss_str:>8}")

log("")
log("Training complete.")
trainer.close()
