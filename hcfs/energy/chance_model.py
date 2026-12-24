"""Event-partition route-energy moments and chance-constrained budgets."""
from dataclasses import dataclass
from statistics import NormalDist
import math

@dataclass(frozen=True)
class Parameters:
    rate: float
    relative_sigma: float
    dt: float = 120.0

def partition(distance, seconds, dt=120.0):
    if distance < 0 or seconds < 0 or dt <= 0:
        raise ValueError('invalid route')
    if distance == 0:
        return []
    if seconds <= 0:
        raise ValueError('positive-distance fallback travel time must be supplied by caller')
    n = int(seconds // dt)
    last = seconds - n * dt
    return [distance * dt / seconds] * n + ([distance * last / seconds] if last > 1e-09 else [])

def moments(legs, p):
    if p.rate <= 0 or p.relative_sigma < 0:
        raise ValueError('invalid fitted parameters')
    ds = [d for leg in legs for d in partition(leg['distance_km'], leg['freeflow_sec'], p.dt)]
    return (p.rate * sum(ds), p.rate ** 2 * p.relative_sigma ** 2 * sum((d * d for d in ds)))

def budget(legs, p, risk):
    if not 0 < risk < 0.5:
        raise ValueError('risk must be between 0 and .5')
    (mu, var) = moments(legs, p)
    return mu + NormalDist().inv_cdf(1 - risk) * math.sqrt(var)

def joint_screen(task, access, p, energy, min_energy=12.0, risk=0.05):
    bt = budget(task, p, risk / 2)
    bc = budget(access, p, risk / 2)
    return dict(task_budget=bt, access_budget=bc, feasible=bt + bc <= energy - min_energy, risk_task=risk / 2, risk_access=risk / 2)
