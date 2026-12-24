"""Primal-dual MAPPO with an additional route-energy cost."""
from math import isfinite
import numpy as np
import torch
from torch.nn import functional as F
from hcfs.learning.cost_statistics import GAMMA, GAE_LAMBDA, rollout_cost, rollout_extent
from hcfs.learning.mappo import LagrangianMAPPO
from hcfs.learning.networks import MLP
from hcfs.learning.rollout import RolloutBuffer
ENERGY_BUDGET = 0.0
OPERATING_BUDGETS = (0.4, 0.5, 0.1)
DUAL_BETA = 0.5
DUAL_MAX = 50.0

def energy_targets(cost, done, values, bootstrap):
    """Scalar fleet cost with the same GAE recurrence and time-major flattening."""
    cost = np.asarray(cost, dtype=np.float32)
    done = np.asarray(done, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    bootstrap = np.asarray(bootstrap, dtype=np.float32)
    if values.ndim != 2 or not len(values) or done.shape != values.shape or (cost.shape != (len(values),)) or (bootstrap.shape != values.shape[1:]) or (not all((np.isfinite(x).all() for x in (cost, done, values, bootstrap)))) or np.any(cost < 0) or np.any((done != 0) & (done != 1)):
        raise ValueError('invalid energy rollout')
    next_values = np.concatenate((values[1:], bootstrap[None, :]), axis=0)
    adv = np.empty_like(values)
    carry = np.zeros_like(bootstrap)
    for t in reversed(range(len(values))):
        active = 1.0 - done[t]
        delta = cost[t] + GAMMA * active * next_values[t] - values[t]
        carry = delta + GAMMA * GAE_LAMBDA * active * carry
        adv[t] = carry
    returns = adv + values
    if not np.isfinite(returns).all() or not np.isfinite(adv).all():
        raise FloatingPointError('nonfinite energy targets')
    return (adv.reshape(-1), returns.reshape(-1))

class EnergyLagrangianMAPPO(LagrangianMAPPO):

    def __init__(self, cfg, global_ctx_dim, *, energy_seed, modules=None):
        if (cfg.K_costs, cfg.gamma, cfg.gae_lambda, cfg.dual_lr) != (3, GAMMA, GAE_LAMBDA, 0.003):
            raise ValueError('learner differs from frozen E40 cost settings')
        super().__init__(cfg, global_ctx_dim, modules=modules)
        device = self.lam.device
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(energy_seed)
            with torch.device('cpu'):
                head = MLP(cfg.obs_dim + global_ctx_dim, 1, cfg.hidden)
        self.energy_critic = head.to(device)
        self.energy_opt = torch.optim.Adam(self.energy_critic.parameters(), lr=cfg.lr)
        self.energy_lambda = torch.zeros(1, dtype=self.lam.dtype, device=device)
        self.energy_ema = None
        self.energy_dual_updates = 0
        self.energy_upper_bound_hits = 0

    @torch.no_grad()
    def energy_value(self, obs, ctx):
        x = np.concatenate((obs, ctx))
        self.energy_critic.eval()
        return float(self.energy_critic(torch.as_tensor(x, dtype=torch.float32, device=self.energy_lambda.device)).item())

    def _energy_adjustment(self, advantage, batch):
        energy = torch.as_tensor(batch['adv_energy'], dtype=torch.float32, device=advantage.device)
        if energy.shape != advantage.shape or not torch.isfinite(energy).all():
            raise ValueError('invalid energy advantage')
        if float(self.energy_lambda.item()) == 0.0:
            return advantage
        return advantage - self.energy_lambda * energy

    def update(self, batch):
        self.energy_critic.train()
        device = self.energy_lambda.device
        obs = torch.as_tensor(batch['o'], dtype=torch.float32, device=device)
        ctx = torch.as_tensor(batch['g'], dtype=torch.float32, device=device)
        targets = torch.as_tensor(batch['ret_energy'], dtype=torch.float32, device=device)
        values = self.energy_critic(torch.cat((obs, ctx), dim=-1)).squeeze(-1)
        if targets.shape != values.shape or not torch.isfinite(targets).all():
            raise ValueError('invalid energy critic target')
        loss = F.mse_loss(values, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite energy critic loss')
        self.energy_opt.zero_grad(set_to_none=True)
        (self.cfg.vf_coef * loss).backward()
        norm = torch.nn.utils.clip_grad_norm_(self.energy_critic.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True)
        stats = super().update(batch)
        self.energy_opt.step()
        if any((not torch.isfinite(p).all() for p in self.energy_critic.parameters())):
            raise FloatingPointError('nonfinite energy critic parameter')
        return {**stats, 'vf_energy_loss': float(loss.item()), 'energy_grad_norm': float(norm.item())}

    def update_energy_dual(self, empirical_cost):
        sample = np.asarray([empirical_cost], dtype=np.float32)
        if not np.isfinite(sample).all() or (sample < 0).any():
            raise ValueError('invalid empirical energy cost')
        if self.energy_ema is None:
            self.energy_ema = np.zeros(1, dtype=np.float32)
        self.energy_ema = DUAL_BETA * self.energy_ema + (1.0 - DUAL_BETA) * sample
        with torch.no_grad():
            ema = torch.as_tensor(self.energy_ema, dtype=torch.float32, device=self.energy_lambda.device)
            self.energy_lambda = torch.clamp(self.energy_lambda + self.cfg.dual_lr * (ema - ENERGY_BUDGET), 0.0, DUAL_MAX)
        self.energy_dual_updates += 1
        self.energy_upper_bound_hits += int(self.energy_lambda.item() == DUAL_MAX)
        return float(self.energy_lambda.item())

class EnergyRolloutBuffer:
    """Native buffer for reward and JC1–JC3, separate scalar per step for JC4."""

    def __init__(self, fleet, obs_dim, ctx_dim, act_dim, *, learn_energy):
        self.native = RolloutBuffer(fleet, obs_dim, ctx_dim, act_dim, 3, GAMMA, GAE_LAMBDA)
        self.learn_energy = learn_energy
        self.cost = []
        self.values = []

    def add_step(self, *, energy_cost, energy_values=None, **native):
        if not isfinite(energy_cost) or energy_cost < 0:
            raise ValueError('invalid coarse JC4')
        if self.learn_energy:
            values = np.asarray(energy_values, dtype=np.float32)
            if values.shape != (self.native.N,) or not np.isfinite(values).all():
                raise ValueError('missing or invalid JC4 values')
            self.values.append(values.copy())
        self.native.add_step(**native)
        self.cost.append(energy_cost)

    def _batch(self, last_vr, last_vc, last_energy):
        batch = self.native.compute_gae_and_flatten(last_vr, last_vc, np.asarray(OPERATING_BUDGETS, dtype=np.float32))
        if self.learn_energy:
            (batch['adv_energy'], batch['ret_energy']) = energy_targets(self.cost, self.native.done, self.values, last_energy)
        return batch

    def batch_at_boundary(self, step, last_vr, last_vc, last_energy=None):
        (start, end) = rollout_extent(step)
        terminal = end == 720
        if len(self.cost) != end - start:
            raise ValueError('incomplete frozen rollout')
        if np.any(self.native.done[-1] != terminal) or any((x.any() for x in self.native.done[:-1])) or (terminal and any((np.asarray(x).any() for x in (last_vr, last_vc, last_energy) if x is not None))):
            raise ValueError('incorrect terminal state or bootstrap')
        return self._batch(last_vr, last_vc, last_energy)

    def discounted_energy(self):
        repeated = np.repeat(np.asarray(self.cost, dtype=np.float32), self.native.N).reshape(-1, 1)
        return float(rollout_cost(repeated, self.native.N, cost_channels=1)[0])

def update_rollout(model, rollout, batch, *, rng, smoke=False):
    """Run existing minibatch PPO order, then original Dual and optional energy Dual."""
    rows = len(batch['o'])
    if rows != len(rollout.cost) * rollout.native.N or not rows:
        raise ValueError('PPO batch and rollout disagree')
    if not smoke and len(rollout.cost) not in (512, 208):
        raise ValueError('update requires a frozen rollout')
    energy = isinstance(model, EnergyLagrangianMAPPO)
    if energy != rollout.learn_energy:
        raise ValueError('rollout/learner arm mismatch')
    indices = np.arange(rows)
    minibatches = 0
    for _ in range(3):
        rng.shuffle(indices)
        for offset in range(0, rows, 512):
            which = indices[offset:offset + 512]
            stats = model.update({key: value[which] if isinstance(value, np.ndarray) and value.ndim and (len(value) == rows) else value for (key, value) in batch.items()})
            if not all((np.isfinite(value).all() for value in stats.values())):
                raise FloatingPointError('nonfinite PPO result')
            minibatches += 1
    if any((not torch.isfinite(p).all() for module in (model.actor, model.vr, *model.vc) for p in module.parameters())):
        raise FloatingPointError('nonfinite shared learner parameter')
    op_costs = rollout_cost(batch['c_true_step'], rollout.native.N)
    op_lambda = model.update_dual(op_costs, np.asarray(OPERATING_BUDGETS, dtype=np.float32), beta=DUAL_BETA, lam_max=DUAL_MAX)
    energy_cost = rollout.discounted_energy()
    energy_lambda = model.update_energy_dual(energy_cost) if energy else None
    return {'minibatches': minibatches, 'ppo_phases': 1, 'dual_updates': 1, 'energy_dual_updates': int(energy), 'JC1_JC3': op_costs.tolist(), 'lambda_1_3': op_lambda.tolist(), 'JC4': energy_cost, 'd_E': ENERGY_BUDGET, 'lambda_E': energy_lambda, 'energy_ema': model.energy_ema.tolist() if energy else None, 'energy_upper_bound_hits': model.energy_upper_bound_hits if energy else None, 'last_minibatch': {k: v.tolist() if isinstance(v, np.ndarray) else v for (k, v) in stats.items()}}

def _energy_state(model):
    return {'budget': ENERGY_BUDGET, 'critic': model.energy_critic.state_dict(), 'optimizer': model.energy_opt.state_dict(), 'ema': model.energy_ema, 'lambda': model.energy_lambda.detach().cpu(), 'dual_updates': model.energy_dual_updates, 'upper_bound_hits': model.energy_upper_bound_hits}
