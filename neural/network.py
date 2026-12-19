"""
Red7Net: ResNet-based policy+value network for AlphaZero.

Input:  (batch, 208) float32 state encoding
Output: policy_logits (batch, 2500), value (batch, 1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from neural.encoder import OBS_DIM, ACTION_DIM


class ResBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.bn2 = nn.BatchNorm1d(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.fc1(x)))
        out = self.bn2(self.fc2(out))
        out = F.relu(out + residual)
        return out


class Red7Net(nn.Module):
    """
    Architecture:
      Input block: Linear(208→256) + BN + ReLU
      6 Residual blocks (256→256)
      Policy head: Linear(256→128) + ReLU → Linear(128→2500)  (raw logits)
      Value head:  Linear(256→64)  + ReLU → Linear(64→1) + Tanh
    """

    def __init__(
        self,
        obs_size:    int = OBS_DIM,
        action_size: int = ACTION_DIM,
        hidden:      int = 256,
        num_blocks:  int = 6,
        score:       bool = False,
    ):
        super().__init__()

        self.input_block = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )

        self.res_blocks = nn.ModuleList(
            [ResBlock(hidden) for _ in range(num_blocks)]
        )

        self.policy_head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128, action_size),
        )

        self.value_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

        # exp 051: optional score head = score difference after the round (mover's side) / 20, linear (no tanh).
        # Last layer starts at zero, so a warm-started net predicts 0 until it learns. forward() is unchanged.
        self.score_head = None
        if score:
            self.score_head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.score_head[2].weight); nn.init.zeros_(self.score_head[2].bias)

    def forward3(self, x: torch.Tensor):
        """(policy_logits, value, score) - score is (batch, 1); needs score=True."""
        h = self.input_block(x)
        for block in self.res_blocks:
            h = block(h)
        return self.policy_head(h), self.value_head(h), self.score_head(h)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (batch, 208)
        Returns:
            policy_logits: (batch, 2500)  — raw logits, softmax applied externally
            value:         (batch, 1)     — in [-1, 1]
        """
        h = self.input_block(x)
        for block in self.res_blocks:
            h = block(h)
        policy_logits = self.policy_head(h)
        value         = self.value_head(h)
        return policy_logits, value


def net_from_state(state_dict) -> "Red7Net":
    """Build an eval-mode Red7Net whose size is inferred from a state dict (so checkpoints of any width/depth load)."""
    hidden = state_dict["input_block.0.weight"].shape[0]
    blocks = 1 + max(int(k.split(".")[1]) for k in state_dict if k.startswith("res_blocks."))
    net = Red7Net(obs_size=state_dict["input_block.0.weight"].shape[1],
                  action_size=state_dict["policy_head.2.weight"].shape[0], hidden=hidden, num_blocks=blocks,
                  score="score_head.0.weight" in state_dict)
    net.load_state_dict(state_dict)
    return net.eval()
