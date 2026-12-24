"""Actor observations, masks and rollout cost statistics."""
from typing import Dict, List, Tuple, Any
import numpy as np
EPS = 1e-09
EXTRA_DIM = 4

def fleet_soc_stats(env) -> Tuple[float, float, float]:
    socs = []
    for v in env.veh.values():
        socs.append(v['E'] / max(EPS, v['B']))
    socs = np.asarray(socs, dtype=np.float32)
    return (float(socs.mean()), float((socs < 0.15).mean()), float((socs < 0.1).mean()))

def feasible_mask_slots(env, feasible: List[Dict[str, Any]]) -> np.ndarray:
    mask = np.zeros((env.act_dim(),), dtype=np.float32)
    for a in feasible:
        idx = a.get('_slot_idx', None)
        if idx is None:
            hot = env.action_to_onehot(a)
            idx = int(np.argmax(hot))
        idx = int(max(0, min(int(idx), env.act_dim() - 1)))
        mask[idx] = 1.0
    if mask.sum() == 0:
        mask[-1] = 1.0
    return mask

def assert_sampled_slot(env, action: Dict[str, Any], sampled_idx: int) -> None:
    """The PPO log-prob is for the sampled slot, even when slots share an action."""
    slot_idx = action.get('_slot_idx')
    encoded_idx = int(np.argmax(env.action_to_onehot(action)))
    if slot_idx is None or int(slot_idx) != int(sampled_idx) or encoded_idx != int(sampled_idx):
        raise AssertionError('Sampled PPO slot and transformed execution slot differ')

def build_obs_aug(env, obs: np.ndarray, veh_state: Dict[str, Any], mask_slots: np.ndarray) -> np.ndarray:
    act_dim = env.act_dim()
    mask_frac = float(np.sum(mask_slots) / max(1, act_dim))
    sid = int(env.nearest_station(int(veh_state['node'])))
    qlen = len(env.station_data[sid]['queue'])
    ports = max(1, getattr(env.scfg, 'ports_per_station', env.station_data[sid].get('ports', 1)))
    occ = float(qlen / ports)
    demand_pressure = float(len(env.pending) / max(1, env.fcfg.N))
    E = float(veh_state.get('E', env.veh[int(veh_state.get('id', 0))]['E'] if 'id' in veh_state else 0.0))
    B = float(veh_state.get('B', 100.0))
    E_min = float(veh_state.get('E_min', getattr(env.fcfg, 'E_min_soc', 0.0) * B))
    soc = E / max(EPS, B)
    soc_min = E_min / max(EPS, B)
    margin_soc = soc - soc_min
    extra = np.array([mask_frac, occ, demand_pressure, float(margin_soc)], dtype=np.float32)
    assert extra.shape[0] == EXTRA_DIM
    return np.concatenate([obs.astype(np.float32), extra], axis=0)

def normalized_discounted_mean(values: np.ndarray, gamma: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim not in (1, 2) or values.shape[0] == 0:
        raise ValueError('Expected a nonempty episode sequence')
    if not 0.0 <= gamma <= 1.0:
        raise ValueError('gamma must lie in [0, 1]')
    weights = np.power(gamma, np.arange(values.shape[0], dtype=np.float64))
    return weights @ values / weights.sum()

def episode_cost_statistics(costs: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Primary Dual episode mean and diagnostic mean; gamma must be one.

    Do not scale costs by reward_scale or use cumulative critic labels here.
    """
    if gamma != 1.0:
        raise ValueError('Full-day costs require gamma=1')
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 2 or costs.shape[1] != 3 or len(costs) == 0 or (not np.isfinite(costs).all()):
        raise ValueError('Expected a nonempty H x 3 episode cost sequence')
    mean = costs.mean(axis=0)
    return (mean, mean.copy())
