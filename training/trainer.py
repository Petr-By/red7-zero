"""Training loop, loss function, and checkpointing for Red7 AlphaZero."""

from __future__ import annotations
import os
import csv
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, TYPE_CHECKING

SCORE_CLIP = 1.5      # same as r7core search.rs (score difference / 20 clipped to +-1.5, i.e. +-30 points)
SCORE_WEIGHT = 0.25   # score loss weight: its target variance is ~4x the value's, so ~equal pull on the trunk

if TYPE_CHECKING:
    from neural.network import Red7Net
    from training.replay_buffer import ReplayBuffer


def compute_loss(
    policy_logits:  torch.Tensor,   # (B, 2500)
    value_pred:     torch.Tensor,   # (B, 1)
    policy_targets: torch.Tensor,   # (B, 2500)
    value_targets:  torch.Tensor,   # (B,)
    mask:           torch.Tensor,   # (B, 2500) bool
) -> tuple:
    """
    Combined policy (cross-entropy) + value (MSE) loss.
    Illegal actions are masked to -inf before softmax.
    """
    policy_logits_m = policy_logits.clone()
    policy_logits_m[~mask] = -1e9

    log_probs   = F.log_softmax(policy_logits_m, dim=-1)
    policy_loss = -(policy_targets * log_probs).sum(dim=-1).mean()
    value_loss  = F.mse_loss(value_pred.squeeze(-1), value_targets)
    total       = policy_loss + value_loss
    return total, policy_loss, value_loss


class Trainer:
    def __init__(
        self,
        network:        'Red7Net',
        optimizer:      torch.optim.Optimizer,
        scheduler:      Optional[torch.optim.lr_scheduler._LRScheduler],
        replay_buffer:  'ReplayBuffer',
        device:         str  = 'cpu',
        batch_size:     int  = 256,
        log_dir:        str  = 'logs',
        checkpoint_dir: str  = 'checkpoints',
    ):
        self.network        = network
        self.optimizer      = optimizer
        self.scheduler      = scheduler
        self.replay_buffer  = replay_buffer
        self.device         = device
        self.batch_size     = batch_size
        self.log_dir        = log_dir
        self.checkpoint_dir = checkpoint_dir
        self.step_count     = 0

        os.makedirs(log_dir,        exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        self._log_file = open(os.path.join(log_dir, 'training_log.csv'), 'a', newline='')
        self._csv = csv.writer(self._log_file)
        if os.path.getsize(os.path.join(log_dir, 'training_log.csv')) == 0:
            self._csv.writerow(['step', 'loss', 'policy_loss', 'value_loss', 'lr'])

    def train_step(self) -> Dict:
        """One gradient update. Returns dict of metrics."""
        if len(self.replay_buffer) < self.batch_size:
            return {}

        has_score = getattr(self.network, "score_head", None) is not None
        if has_score:
            states_np, policies_np, values_np, masks_np, scores_np = self.replay_buffer.sample(self.batch_size, scores=True)
        else:
            states_np, policies_np, values_np, masks_np = self.replay_buffer.sample(self.batch_size)

        states_t   = torch.tensor(states_np,   device=self.device)
        policies_t = torch.tensor(policies_np, device=self.device)
        values_t   = torch.tensor(values_np,   device=self.device)
        masks_t    = torch.tensor(masks_np,    device=self.device)

        self.network.train()
        if has_score:
            policy_logits, value_pred, score_pred = self.network.forward3(states_t)
        else:
            policy_logits, value_pred = self.network(states_t)

        loss, p_loss, v_loss = compute_loss(
            policy_logits, value_pred, policies_t, values_t, masks_t
        )
        s_loss = None
        if has_score:                    # exp 051: MSE on the clipped score difference / 20, where a target exists
            st = torch.tensor(scores_np, device=self.device)
            ok = ~torch.isnan(st)
            if ok.any():
                s_loss = F.mse_loss(score_pred.squeeze(-1)[ok], st[ok].clamp(-SCORE_CLIP, SCORE_CLIP))
                loss = loss + SCORE_WEIGHT * s_loss

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self.optimizer.step()
        if self.scheduler:
            self.scheduler.step()

        self.step_count += 1
        lr  = self.optimizer.param_groups[0]['lr']
        row = {
            'loss':        loss.item(),
            'policy_loss': p_loss.item(),
            'value_loss':  v_loss.item(),
            'lr':          lr,
        }
        if s_loss is not None:
            row['score_loss'] = s_loss.item()
        self._csv.writerow([self.step_count, row['loss'], row['policy_loss'],
                             row['value_loss'], lr])
        self._log_file.flush()
        return row

    def save_checkpoint(self, tag: str = '') -> str:
        name = f"checkpoint_{self.step_count}{('_' + tag) if tag else ''}.pt"
        path = os.path.join(self.checkpoint_dir, name)
        torch.save({
            'step':            self.step_count,
            'model_state':     self.network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
        }, path)
        return path

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.network.load_state_dict(ckpt['model_state'])
        self.optimizer.load_state_dict(ckpt['optimizer_state'])
        self.step_count = ckpt.get('step', 0)

    def close(self) -> None:
        self._log_file.close()
