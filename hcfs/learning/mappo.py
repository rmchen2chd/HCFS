"""MAPPO, primal-dual MAPPO and fixed-penalty MAPPO."""
from __future__ import annotations
from typing import Dict, Tuple, Optional, List
import numpy as np
import torch
from hcfs.learning.gradients import clip_gradients
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def check_tensor_for_nan(tensor, name='tensor'):
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f'NaN or Inf found in {name}!')

def apply_gradient_clipping(model, max_norm=1.0):
    for (name, param) in model.named_parameters():
        if param.grad is not None:
            torch.nn.utils.clip_grad_norm_(param, max_norm)

def _as_finite(t: torch.Tensor, fill: float=0.0) -> torch.Tensor:
    """Replace NaN/Inf values to prevent a single bad batch corrupting networks."""
    return torch.nan_to_num(t, nan=float(fill), posinf=float(fill), neginf=float(fill))

def _safe_action_mask(mask: torch.Tensor) -> torch.Tensor:
    """Ensure every row has at least one valid action slot.

    PPO batches can contain old masks. If a row is accidentally all-zero or
    contains NaN/Inf, Categorical(logits=masked_logits) can become invalid.
    We sanitize masks and fall back to the final slot, which is noop/idle in
    this project.
    """
    mask = _as_finite(mask, fill=0.0)
    mask = (mask > 0.5).to(dtype=torch.float32)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    bad = mask.sum(dim=-1) <= 0.5
    if bad.any():
        mask = mask.clone()
        mask[bad, :] = 0.0
        mask[bad, -1] = 1.0
    return mask

def _safe_normalize_advantage(adv: torch.Tensor, learn: torch.Tensor) -> torch.Tensor:
    """Normalize advantages on learnable samples without NaNs.

    torch.std defaults to unbiased=True; with only one learnable sample this
    returns NaN. That NaN can immediately poison the actor update. We use
    unbiased=False and handle the n<2 case explicitly. Non-learnable samples
    are later multiplied by learn, but we still sanitize them for safety.
    """
    adv = _as_finite(adv, fill=0.0).clone()
    learn = _as_finite(learn, fill=0.0)
    w = (learn > 0.5) & torch.isfinite(adv)
    n = int(w.sum().item())
    if n >= 2:
        mean = adv[w].mean()
        std = adv[w].std(unbiased=False)
        if torch.isfinite(std) and float(std.detach().cpu().item()) > 1e-08:
            adv = (adv - mean) / (std + 1e-08)
        else:
            adv[w] = adv[w] - mean
    elif n == 1:
        adv[w] = 0.0
    else:
        adv.zero_()
    return _as_finite(adv, fill=0.0)

class LagrangianMAPPO:
    """Multi-agent PPO (CTDE) + Lagrangian costs.

    PPO objective uses Lagrangian advantage:
      A = A_r - sum_k lambda_k * A_c_k

    """

    def update_lr(self, step):
        self.cfg.lr = self.cfg.lr * self.cfg.decay_rate ** int(step / self.cfg.decay_steps)

    def __init__(self, cfg: MAPPOConfig, global_ctx_dim: int, *, modules=None):
        self.cfg = cfg
        self.act_dim = cfg.act_dim
        self.K = cfg.K_costs
        self.actor = CategoricalPolicy(cfg.obs_dim, cfg.act_dim, cfg.hidden).to(DEVICE) if modules is None else modules[0]
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        critic_in = cfg.obs_dim + global_ctx_dim
        self.vr = MLP(critic_in, 1, cfg.hidden).to(DEVICE) if modules is None else modules[1]
        self.vc = nn.ModuleList([MLP(critic_in, 1, cfg.hidden).to(DEVICE) for _ in range(self.K)] if modules is None else modules[2])
        self.v_opt = torch.optim.Adam(list(self.vr.parameters()) + list(self.vc.parameters()), lr=cfg.lr)
        self.lam = torch.zeros(self.K, device=DEVICE)
        self._Jc_ema = None

    @torch.no_grad()
    def value(self, obs: np.ndarray, g: np.ndarray) -> Tuple[float, List[float]]:
        """Return critics V_r, [V_c_k]."""
        self.vr.eval()
        for m in self.vc:
            m.eval()
        o = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        gg = torch.tensor(g, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        og = torch.cat([o, gg], dim=-1)
        vr = float(self.vr(og).item())
        vc = [float(m(og).item()) for m in self.vc]
        return (vr, vc)

    @torch.no_grad()
    def act(self, obs: np.ndarray, g: np.ndarray, mask_slots: Optional[np.ndarray]=None, greedy: bool=False) -> Tuple[int, Dict]:
        self.actor.eval()
        o = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        mask = None
        if mask_slots is not None:
            mask = torch.tensor(mask_slots, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        logits = self.actor(o, mask)
        logits = torch.clamp(_as_finite(logits, fill=0.0), min=-10, max=10)
        dist = Categorical(logits=logits)
        if greedy:
            a = int(torch.argmax(logits, dim=-1).item())
        else:
            a = int(dist.sample().item())
        logp = float(dist.log_prob(torch.tensor([a], device=DEVICE)).item())
        ent = float(dist.entropy().item())
        (vr, vc) = self.value(obs, g)
        return (a, {'logp': logp, 'entropy': ent, 'v_r': vr, 'v_c': vc})

    def _energy_adjustment(self, advantage, batch):
        """Opt-in adjustment before the existing combined-advantage normalization."""
        return advantage

    def update(self, batch: Dict) -> Dict:
        self.actor.train()
        self.vr.train()
        for m in self.vc:
            m.train()
        o = torch.tensor(batch['o'], dtype=torch.float32, device=DEVICE)
        g = torch.tensor(batch['g'], dtype=torch.float32, device=DEVICE)
        check_tensor_for_nan(o, name='observations')
        check_tensor_for_nan(g, name='global_context')
        a = torch.tensor(batch['a'], dtype=torch.int64, device=DEVICE)
        old_logp = torch.tensor(batch['logp'], dtype=torch.float32, device=DEVICE)
        mask = _safe_action_mask(torch.tensor(batch['mask'], dtype=torch.float32, device=DEVICE))
        learn = torch.tensor(batch['learn'], dtype=torch.float32, device=DEVICE)
        adv_r = torch.tensor(batch['adv_r'], dtype=torch.float32, device=DEVICE)
        adv_c = torch.tensor(batch['adv_c'], dtype=torch.float32, device=DEVICE)
        ret_r = torch.tensor(batch['ret_r'], dtype=torch.float32, device=DEVICE)
        ret_c = torch.tensor(batch['ret_c'], dtype=torch.float32, device=DEVICE)
        og = torch.cat([o, g], dim=-1)
        vr = self.vr(og).squeeze(-1)
        vc = torch.stack([m(og).squeeze(-1) for m in self.vc], dim=1)
        check_tensor_for_nan(vr, name='vr')
        check_tensor_for_nan(vc, name='vc')
        adv = adv_r - (adv_c * self.lam.view(1, -1)).sum(dim=1)
        adv = self._energy_adjustment(adv, batch)
        check_tensor_for_nan(adv, name='adv')
        with torch.no_grad():
            active = learn > 0.5
            adv_raw_std = adv[active].std(unbiased=False) if active.any() else adv.new_zeros(())
            adv_r_std = adv_r[active].std(unbiased=False) if active.any() else adv.new_zeros(())
            adv_c_std = adv_c[active].std(unbiased=False) if active.any() else adv.new_zeros(())
        with torch.no_grad():
            adv = _safe_normalize_advantage(adv, learn)
        logits = self.actor(o, mask)
        logits = torch.clamp(_as_finite(logits, fill=0.0), min=-10, max=10)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(a)
        ratio = torch.exp(logp - old_logp)
        with torch.no_grad():
            log_ratio = logp - old_logp
            approx_kl = ((ratio - 1.0 - log_ratio) * learn).sum() / (learn.sum() + 1e-09)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv
        policy_loss = -torch.min(surr1, surr2)
        ent = dist.entropy()
        policy_loss = (policy_loss * learn).sum() / (learn.sum() + 1e-09)
        ent_loss = -(ent * learn).sum() / (learn.sum() + 1e-09)
        actor_loss = policy_loss + self.cfg.ent_coef * ent_loss
        vf_loss_r = F.mse_loss(vr, ret_r)
        vf_loss_c = F.mse_loss(vc, ret_c)
        vf_loss = vf_loss_r + vf_loss_c
        apply_gradient_clipping(self.actor, max_norm=self.cfg.max_grad_norm)
        apply_gradient_clipping(self.vr, max_norm=self.cfg.max_grad_norm)
        for m in self.vc:
            apply_gradient_clipping(m, max_norm=self.cfg.max_grad_norm)
        audit = getattr(self, '_daymean_audit', None)
        if audit is not None:
            audit.observe_update(locals())
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_grad_norm = clip_gradients(self, 'actor', self.actor.parameters(), self.cfg.max_grad_norm)
        self.actor_opt.step()
        self.v_opt.zero_grad(set_to_none=True)
        (self.cfg.vf_coef * vf_loss).backward()
        value_grad_norm = clip_gradients(self, 'value', list(self.vr.parameters()) + list(self.vc.parameters()), self.cfg.max_grad_norm)
        self.v_opt.step()
        return {'actor_loss': float(actor_loss.item()), 'vf_loss': float(vf_loss.item()), 'vf_reward_loss': float(vf_loss_r.item()), 'vf_cost_loss': float(vf_loss_c.item()), 'entropy': float(((ent * learn).sum() / (learn.sum() + 1e-09)).item()), 'approx_kl': float(approx_kl.item()), 'adv_raw_std': float(adv_raw_std.item()), 'adv_reward_std': float(adv_r_std.item()), 'adv_cost_std': float(adv_c_std.item()), 'actor_grad_norm': float(actor_grad_norm.item()), 'value_grad_norm': float(value_grad_norm.item()), 'lam': self.lam.detach().cpu().numpy().reshape(-1)}

    def update_dual(self, Jc: np.ndarray, d_th: np.ndarray, beta: float=0.5, lam_max: float=50.0) -> np.ndarray:
        """
        Update multipliers ONCE per rollout, using one-step cost statistics.

        Jc: (K,) mean *one-step* costs over rollout, same meaning as KPI rates (0~1).
        d_th: (K,) thresholds, same meaning.
        beta: EMA smoothing to reduce oscillation.
        """
        Jc = np.asarray(Jc, dtype=np.float32).reshape(-1)
        d_th = np.asarray(d_th, dtype=np.float32).reshape(-1)
        if self._Jc_ema is None:
            self._Jc_ema = np.zeros((self.K,), dtype=np.float32)
        self._Jc_ema = beta * self._Jc_ema + (1.0 - beta) * Jc
        with torch.no_grad():
            J = torch.tensor(self._Jc_ema, dtype=torch.float32, device=DEVICE)
            d = torch.tensor(d_th, dtype=torch.float32, device=DEVICE)
            self.lam = torch.clamp(self.lam + self.cfg.dual_lr * (J - d), min=0.0, max=lam_max)
        return self.lam.detach().cpu().numpy().reshape(-1)

class MAPPO:
    """Pure MAPPO baseline.

    This baseline uses the same masked actor and CTDE reward critic as HMCRL,
    but it does not use cost advantages, fixed penalties, or Lagrange multipliers.
    It is intended for:
        MAPPO = Pure + no shield + no DEB
        No-Dual = Pure + shield + DEB
    """

    def __init__(self, cfg: MAPPOConfig, global_ctx_dim: int, *, modules=None, zero_cost_heads=False):
        self.cfg = cfg
        self.act_dim = cfg.act_dim
        self.K = cfg.K_costs
        self.actor = CategoricalPolicy(cfg.obs_dim, cfg.act_dim, cfg.hidden).to(DEVICE) if modules is None else modules[0]
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        critic_in = cfg.obs_dim + global_ctx_dim
        self.vr = MLP(critic_in, 1, cfg.hidden).to(DEVICE) if modules is None else modules[1]
        self.vc = nn.ModuleList([] if zero_cost_heads else [MLP(critic_in, 1, cfg.hidden).to(DEVICE) for _ in range(self.K)])
        self.v_opt = torch.optim.Adam(list(self.vr.parameters()), lr=cfg.lr)
        if not zero_cost_heads:
            self.lam = torch.zeros(self.K, device=DEVICE)

    @torch.no_grad()
    def value(self, obs: np.ndarray, g: np.ndarray) -> Tuple[float, List[float]]:
        self.vr.eval()
        o = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        gg = torch.tensor(g, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        og = torch.cat([o, gg], dim=-1)
        vr = float(self.vr(og).item())
        vc = [0.0 for _ in range(self.K)]
        return (vr, vc)

    @torch.no_grad()
    def act(self, obs: np.ndarray, g: np.ndarray, mask_slots: Optional[np.ndarray]=None, greedy: bool=False) -> Tuple[int, Dict]:
        self.actor.eval()
        o = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        mask = None
        if mask_slots is not None:
            mask = torch.tensor(mask_slots, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        logits = self.actor(o, mask)
        logits = torch.clamp(_as_finite(logits, fill=0.0), min=-10, max=10)
        dist = Categorical(logits=logits)
        if greedy:
            a = int(torch.argmax(logits, dim=-1).item())
        else:
            a = int(dist.sample().item())
        logp = float(dist.log_prob(torch.tensor([a], device=DEVICE)).item())
        ent = float(dist.entropy().item())
        (vr, vc) = self.value(obs, g)
        return (a, {'logp': logp, 'entropy': ent, 'v_r': vr, 'v_c': vc})

    def update(self, batch: Dict) -> Dict:
        self.actor.train()
        self.vr.train()
        o = torch.tensor(batch['o'], dtype=torch.float32, device=DEVICE)
        g = torch.tensor(batch['g'], dtype=torch.float32, device=DEVICE)
        a = torch.tensor(batch['a'], dtype=torch.int64, device=DEVICE)
        old_logp = torch.tensor(batch['logp'], dtype=torch.float32, device=DEVICE)
        mask = _safe_action_mask(torch.tensor(batch['mask'], dtype=torch.float32, device=DEVICE))
        learn = torch.tensor(batch['learn'], dtype=torch.float32, device=DEVICE)
        adv_r = torch.tensor(batch['adv_r'], dtype=torch.float32, device=DEVICE)
        ret_r = torch.tensor(batch['ret_r'], dtype=torch.float32, device=DEVICE)
        og = torch.cat([o, g], dim=-1)
        vr = self.vr(og).squeeze(-1)
        adv = adv_r
        with torch.no_grad():
            adv = _safe_normalize_advantage(adv, learn)
        logits = self.actor(o, mask)
        logits = torch.clamp(_as_finite(logits, fill=0.0), min=-10, max=10)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(a)
        ratio = torch.exp(logp - old_logp)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv
        policy_loss_vec = -torch.min(surr1, surr2)
        ent = dist.entropy()
        denom = learn.sum() + 1e-09
        policy_loss = (policy_loss_vec * learn).sum() / denom
        ent_loss = -(ent * learn).sum() / denom
        actor_loss = policy_loss + self.cfg.ent_coef * ent_loss
        vf_loss = F.mse_loss(vr, ret_r)
        audit = getattr(self, '_daymean_audit', None)
        if audit is not None:
            audit.observe_update(locals())
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        clip_gradients(self, 'actor', self.actor.parameters(), self.cfg.max_grad_norm)
        self.actor_opt.step()
        self.v_opt.zero_grad(set_to_none=True)
        (self.cfg.vf_coef * vf_loss).backward()
        clip_gradients(self, 'value', self.vr.parameters(), self.cfg.max_grad_norm)
        self.v_opt.step()
        return {'actor_loss': float(actor_loss.item()), 'vf_loss': float(vf_loss.item()), 'entropy': float((ent * learn).sum().item() / float(denom.detach().cpu().item()))}

    def update_dual(self, *args, **kwargs) -> np.ndarray:
        if not hasattr(self, 'lam'):
            raise RuntimeError('Experiment B reward-only model has no Dual state')
        with torch.no_grad():
            self.lam.zero_()
        return self.lam.detach().cpu().numpy().reshape(-1)

class PenaltyMAPPO:
    """Fixed-penalty MAPPO baseline.

    The actor advantage is
        A = A_r - penalty_coef * sum_k penalty_weights[k] * A_c_k
    with fixed penalty weights. No dual variable is updated.
    """

    def __init__(self, cfg: MAPPOConfig, global_ctx_dim: int):
        self.cfg = cfg
        self.act_dim = cfg.act_dim
        self.K = cfg.K_costs
        self.actor = CategoricalPolicy(cfg.obs_dim, cfg.act_dim, cfg.hidden).to(DEVICE)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        critic_in = cfg.obs_dim + global_ctx_dim
        self.vr = MLP(critic_in, 1, cfg.hidden).to(DEVICE)
        self.vc = nn.ModuleList([MLP(critic_in, 1, cfg.hidden).to(DEVICE) for _ in range(self.K)])
        self.v_opt = torch.optim.Adam(list(self.vr.parameters()) + list(self.vc.parameters()), lr=cfg.lr)
        self.cost_factor = float(getattr(cfg, 'penalty_coef', 1.0))
        w = list(getattr(cfg, 'penalty_weights', (1.0, 1.0, 1.0)))
        if len(w) < self.K:
            w = w + [1.0] * (self.K - len(w))
        self.penalty_weights = np.asarray(w[:self.K], dtype=np.float32)
        self.lam = torch.zeros(self.K, device=DEVICE)

    @torch.no_grad()
    def value(self, obs: np.ndarray, g: np.ndarray) -> Tuple[float, List[float]]:
        self.vr.eval()
        for m in self.vc:
            m.eval()
        o = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        gg = torch.tensor(g, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        og = torch.cat([o, gg], dim=-1)
        vr = float(self.vr(og).item())
        vc = [float(m(og).item()) for m in self.vc]
        return (vr, vc)

    @torch.no_grad()
    def act(self, obs: np.ndarray, g: np.ndarray, mask_slots: Optional[np.ndarray]=None, greedy: bool=False) -> Tuple[int, Dict]:
        self.actor.eval()
        o = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        mask = None
        if mask_slots is not None:
            mask = torch.tensor(mask_slots, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        logits = self.actor(o, mask)
        logits = torch.clamp(_as_finite(logits, fill=0.0), min=-10, max=10)
        dist = Categorical(logits=logits)
        if greedy:
            a = int(torch.argmax(logits, dim=-1).item())
        else:
            a = int(dist.sample().item())
        logp = float(dist.log_prob(torch.tensor([a], device=DEVICE)).item())
        ent = float(dist.entropy().item())
        (vr, vc) = self.value(obs, g)
        return (a, {'logp': logp, 'entropy': ent, 'v_r': vr, 'v_c': vc})

    def update(self, batch: Dict) -> Dict:
        self.actor.train()
        self.vr.train()
        for m in self.vc:
            m.train()
        o = torch.tensor(batch['o'], dtype=torch.float32, device=DEVICE)
        g = torch.tensor(batch['g'], dtype=torch.float32, device=DEVICE)
        a = torch.tensor(batch['a'], dtype=torch.int64, device=DEVICE)
        old_logp = torch.tensor(batch['logp'], dtype=torch.float32, device=DEVICE)
        mask = _safe_action_mask(torch.tensor(batch['mask'], dtype=torch.float32, device=DEVICE))
        learn = torch.tensor(batch['learn'], dtype=torch.float32, device=DEVICE)
        adv_r = torch.tensor(batch['adv_r'], dtype=torch.float32, device=DEVICE)
        adv_c = torch.tensor(batch['adv_c'], dtype=torch.float32, device=DEVICE)
        ret_r = torch.tensor(batch['ret_r'], dtype=torch.float32, device=DEVICE)
        ret_c = torch.tensor(batch['ret_c'], dtype=torch.float32, device=DEVICE)
        og = torch.cat([o, g], dim=-1)
        vr = self.vr(og).squeeze(-1)
        vc = torch.stack([m(og).squeeze(-1) for m in self.vc], dim=1)
        w_cost = torch.tensor(self.penalty_weights, dtype=torch.float32, device=DEVICE).view(1, -1)
        adv = adv_r - self.cost_factor * (adv_c * w_cost).sum(dim=1)
        with torch.no_grad():
            adv = _safe_normalize_advantage(adv, learn)
        logits = self.actor(o, mask)
        logits = torch.clamp(_as_finite(logits, fill=0.0), min=-10, max=10)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(a)
        ratio = torch.exp(logp - old_logp)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv
        policy_loss_vec = -torch.min(surr1, surr2)
        ent = dist.entropy()
        denom = learn.sum() + 1e-09
        policy_loss = (policy_loss_vec * learn).sum() / denom
        ent_loss = -(ent * learn).sum() / denom
        actor_loss = policy_loss + self.cfg.ent_coef * ent_loss
        vf_loss_r = F.mse_loss(vr, ret_r)
        vf_loss_c = F.mse_loss(vc, ret_c)
        vf_loss = vf_loss_r + vf_loss_c
        audit = getattr(self, '_daymean_audit', None)
        if audit is not None:
            audit.observe_update(locals())
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        clip_gradients(self, 'actor', self.actor.parameters(), self.cfg.max_grad_norm)
        self.actor_opt.step()
        self.v_opt.zero_grad(set_to_none=True)
        (self.cfg.vf_coef * vf_loss).backward()
        clip_gradients(self, 'value', list(self.vr.parameters()) + list(self.vc.parameters()), self.cfg.max_grad_norm)
        self.v_opt.step()
        return {'actor_loss': float(actor_loss.item()), 'vf_loss': float(vf_loss.item()), 'entropy': float((ent * learn).sum().item() / float(denom.detach().cpu().item())), 'penalty_coef': float(self.cost_factor), 'lam': self.lam.detach().cpu().numpy().reshape(-1)}

    def update_dual(self, *args, **kwargs) -> np.ndarray:
        with torch.no_grad():
            self.lam.zero_()
        return self.lam.detach().cpu().numpy().reshape(-1)
from hcfs.learning.networks import MAPPOConfig, MLP, CategoricalPolicy, DEVICE
