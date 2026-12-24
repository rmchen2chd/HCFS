"""Budgeted robust route-energy protection."""
from dataclasses import dataclass
import math
from hcfs.energy.chance_model import partition

@dataclass(frozen=True)
class Parameters:
    rate: float
    relative_sigma: float
    kappa: float
    width_sigma: float = 3.0
    dt: float = 120.0

    def __post_init__(self):
        if not all((math.isfinite(x) for x in (self.rate, self.relative_sigma, self.kappa, self.width_sigma, self.dt))):
            raise ValueError('Nonfinite robust parameter')
        if min(self.rate, self.relative_sigma, self.width_sigma, self.dt) <= 0 or self.kappa < 0:
            raise ValueError('Invalid robust parameter')

def events(legs, p):
    ds = []
    for leg in legs:
        (d, t) = (float(leg['distance_km']), float(leg['freeflow_sec']))
        if not math.isfinite(d + t) or d < 0 or t < 0 or (d > 0 and t <= 0):
            raise ValueError('Invalid online route geometry')
        if d:
            ds.extend(partition(d, t, p.dt))
    return ds

def support(deltas, gamma):
    """Exact continuous knapsack: full largest deltas and one fractional delta."""
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError('Invalid Gamma')
    values = sorted((float(x) for x in deltas), reverse=True)
    if any((not math.isfinite(x) or x < 0 for x in values)):
        raise ValueError('Invalid deviation')
    g = min(float(len(values)), gamma)
    k = int(g)
    return math.fsum(values[:k]) + (g - k) * values[k] if k < len(values) else math.fsum(values)

def minimal_gamma(deltas, excess):
    """Inverse support for CALIBRATION TOTALS, not eventwise set membership."""
    if excess <= 0:
        return 0.0
    left = float(excess)
    for (i, x) in enumerate(sorted(deltas, reverse=True)):
        if x <= 0:
            break
        if left <= x:
            return i + left / x
        left -= x
    return math.inf

def ledger(legs, p, gamma=None):
    ds = events(legs, p)
    m = len(ds)
    g = min(float(m), p.kappa * math.sqrt(m)) if gamma is None else min(float(m), float(gamma))
    mu = p.rate * math.fsum(ds)
    deviations = [p.rate * d * p.width_sigma * p.relative_sigma for d in ds]
    return dict(mean_kwh=mu, budget_kwh=mu + support(deviations, g), gamma=g, event_count=m, sum_distance_squared=math.fsum((d * d for d in ds)), legs=legs, model='Bertsimas-Sim adverse-energy envelope; no unconditional probability claim')

def joint(task, access, p):
    """One Gamma for the concatenation. Task is a row of that SAME uncertainty set."""
    whole = ledger(task + access, p)
    t = ledger(task, p, whole['gamma'])
    return (t, whole)

def calibration_score(legs, actual, p, task_actual=None):
    ds = events(legs, p)
    m = len(ds)
    if not m:
        raise ValueError('Zero-event calibration route')
    delta = [p.rate * d * p.width_sigma * p.relative_sigma for d in ds]
    need = minimal_gamma(delta, float(actual) - p.rate * math.fsum(ds))
    if task_actual is not None:
        td = events(legs[:-1], p)
        need = max(need, minimal_gamma([p.rate * d * p.width_sigma * p.relative_sigma for d in td], float(task_actual) - p.rate * math.fsum(td)))
    return need / math.sqrt(m)
