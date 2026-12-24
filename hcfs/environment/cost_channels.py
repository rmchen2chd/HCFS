"""Operational auxiliary-cost channel selection."""
import math
import numpy as np
MODES = {'resource_pressure': ('C3_charging_resource_pressure_diagnostic', 'charging_resource_pressure', 0.1), 'waiting_ratio': ('C3_charging_waiting', 'charging_waiting', 1 / 48)}

def select_cost(mode, info, base_costs):
    (key, label, _) = MODES[mode]
    selected = float(info[key])
    costs = np.array(base_costs, copy=True)
    if costs.shape != (3,) or costs.dtype != np.float32 or (not np.isfinite(costs).all()):
        raise ValueError('bad P5 transition cost vector')
    if not math.isfinite(selected) or selected < 0.0:
        raise ValueError('bad JC3 input')
    if mode == 'waiting_ratio' and np.float32(selected) != costs[2]:
        raise ValueError('waiting diagnostics and P5 buffer disagree')
    costs[2] = np.float32(selected)
    if not np.isfinite(costs[2]):
        raise ValueError('JC3 cannot be represented in the buffer')
    result = dict(info, costs=costs, JC3_selected=float(costs[2]), jc3_mode=mode)
    result[f'JC3_{label}'] = float(costs[2])
    return (result, costs)
