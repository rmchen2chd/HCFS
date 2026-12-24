"""Policy and value networks and MAPPO hyperparameters."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional
import torch
import torch.nn as nn
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@dataclass
class MAPPOConfig:
    obs_dim: int
    act_dim: int
    hidden: int = 256
    lr: float = 0.0003
    decay_rate = 0.9
    decay_steps = 1000
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    K_costs: int = 3
    dual_lr: float = 0.003
    reward_scale: float = 0.1
    penalty_coef: float = 1.0
    penalty_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)

class MLP(nn.Module):

    def __init__(self, inp: int, out: int, hidden: int=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class CategoricalPolicy(nn.Module):
    """Discrete policy over fixed action slots [0..act_dim-1]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int=256):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.logits = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor, mask_slots: Optional[torch.Tensor]=None) -> torch.Tensor:
        x = self.backbone(obs)
        logits = self.logits(x)
        if mask_slots is not None:
            logits = logits.masked_fill(mask_slots <= 0.5, -1000000000.0)
        return logits
