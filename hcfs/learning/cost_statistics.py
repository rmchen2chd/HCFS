"""Normalized discounted costs for rollout-level dual updates."""
import numpy as np
GAMMA = 0.9
GAE_LAMBDA = 0.95

def rollout_extent(step):
    """Return the half-open interval within the operating day for an update."""
    boundary = (step - 1) % DAY_STEPS + 1
    if boundary == ROLLOUT_STEPS:
        return (0, boundary)
    if boundary == DAY_STEPS:
        return (ROLLOUT_STEPS, boundary)
    raise ValueError(f'No PPO update at coarse step {step}')

def rollout_cost(flattened_cost, fleet_size, *, cost_channels=3):
    """Match the historical float32 estimator and its time-major agent reduction."""
    cost = np.asarray(flattened_cost, np.float32)
    if cost.ndim != 2 or cost.shape[1] != cost_channels or len(cost) % fleet_size or (not len(cost)):
        raise ValueError('Invalid repeated time-major costs')
    steps = len(cost) // fleet_size
    sequence = cost.reshape(steps, fleet_size, cost_channels).mean(axis=1)
    weights = (GAMMA ** np.arange(steps, dtype=np.float32)).reshape(-1, 1)
    return (weights * sequence).sum(axis=0) / (weights.sum(axis=0) + 1e-09)
from hcfs.training.observations import normalized_discounted_mean, episode_cost_statistics
