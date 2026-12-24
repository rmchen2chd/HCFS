"""Robust feasibility checks and admissible candidate handling."""
import math, time
import numpy as np
import hcfs.baselines.execution as transport
from hcfs.energy.robust_model import ledger

def probabilities(model, obs, g, mask):
    import torch
    from torch.distributions import Categorical
    from hcfs.learning.mappo import _as_finite
    with torch.no_grad():
        o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=next(model.actor.parameters()).device).unsqueeze(0)
        m = torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=next(model.actor.parameters()).device).unsqueeze(0)
        logits = _as_finite(model.actor(o, m), fill=0.0).clamp(-10, 10)
        logits = logits.masked_fill(m <= 0, -torch.inf)
        return Categorical(logits=logits).probs[0].detach().cpu().numpy()

def best_slot(choices, mask, probs, feasible):
    """Policy is slot-categorical. Duplicate identity: highest-p slot; ties lowest index."""
    if len(choices) != len(mask) or len(probs) != len(mask):
        raise ValueError('Slot dimensions differ')
    representatives = {}
    for (i, a) in enumerate(choices):
        if not mask[i] or not feasible[i]:
            continue
        if not math.isfinite(float(probs[i])) or probs[i] < 0:
            raise ValueError('Invalid probability')
        key = tuple(transport.identity(a))
        old = representatives.get(key)
        if old is None or (-float(probs[i]), i) < (-float(probs[old]), old):
            representatives[key] = i
    return min(representatives.values(), key=lambda i: (-float(probs[i]), i), default=None)

class RobustActionFilter(transport.BasicRecovery):

    def __init__(self, *args):
        super().__init__(*args)
        self.budget_ns = []
        self.optimization_ns = []

    def budget(self, legs, gamma=None):
        start = time.perf_counter_ns()
        out = ledger(legs, self.p, gamma)
        self.budget_ns.append(time.perf_counter_ns() - start)
        return out

    def direct(self, v, sid):
        if sid not in self.q.station_data:
            return dict(feasible=False, reason='unknown_station')
        sn = int(self.q.station_data[sid]['node'])
        c = self.budget([transport.leg(self.q, v['node'], sn)])
        margin = float(v['E']) - float(v['E_min']) - c['budget_kwh']
        out = dict(feasible=False, reason='station_energy', task=None, access=c, station=int(sid), required_kwh=c['budget_kwh'], margin_kwh=margin)
        if margin < -transport.TOL:
            return out
        (ok, arrival) = self.qualification(v, sid, float(v['E']) - c['budget_kwh'], self.travel(v['node'], sn))
        out.update(feasible=ok, reason='pass' if ok else 'station_qualification', arrival_sec=arrival)
        return out

    def check(self, v, a):
        typ = a['type']
        if typ in ('idle', 'noop'):
            return dict(feasible=True, reason='non_travel', task=None, access=None, required_kwh=0.0)
        if typ == 'charge':
            return self.direct(v, int(a['target']))
        if typ not in ('order', 'reloc'):
            raise ValueError('Unknown action type: ' + str(typ))
        (legs, end) = transport.task_legs(self.q, v, a)
        available = float(v['E']) - float(v['E_min'])
        t0 = self.budget(legs)
        out = dict(feasible=False, reason='task_energy', task=t0, access=None, required_kwh=t0['budget_kwh'], margin_kwh=available - t0['budget_kwh'], station=None)
        if t0['budget_kwh'] > available + transport.TOL:
            return out
        task_time = sum((self.travel(l['src'], l['dst']) for l in legs))
        attempts = []
        for sid in self.ordered_stations(end):
            sn = int(self.q.station_data[sid]['node'])
            access = [transport.leg(self.q, end, sn)]
            whole = self.budget(legs + access)
            task = self.budget(legs, whole['gamma'])
            need = whole['budget_kwh']
            residual = float(self.q.route_residual_margin(v['node'], end)) + float(self.q.route_residual_margin(end, sn))
            if residual != 0.0:
                raise ValueError('Nonzero residual requires explicit protocol review')
            if max(task['budget_kwh'], need) > available + transport.TOL:
                attempts.append(dict(station=int(sid), reason='shared_budget_energy', required_kwh=need))
                continue
            (ok, arrival) = self.qualification(v, sid, float(v['E']) - need, task_time + self.travel(end, sn))
            attempts.append(dict(station=int(sid), reason='pass' if ok else 'station_qualification', required_kwh=need))
            if ok:
                return dict(feasible=True, reason='pass', task=task, access=None, joint=whole, shared_gamma=whole['gamma'], required_kwh=need, margin_kwh=available - need, station=int(sid), arrival_sec=arrival, attempts=attempts)
        out.update(reason='no_qualified_access_station', attempts=attempts)
        return out

    def optimize(self, v, proposed, choices, mask, probs):
        started = time.perf_counter_ns()
        proof = self.check(v, proposed)
        if proof['feasible']:
            self.last = dict(intervened=False, robust_candidates_examined=1, empty=False, selected_slot=proposed.get('_slot_idx'), distinct_feasible=None)
            result = (self.tag(v, proposed, proof, 'proposed'), proof)
        else:
            cache = {}
            checks = []
            for (i, a) in enumerate(choices):
                key = tuple(transport.identity(a))
                if mask[i] and key not in cache:
                    cache[key] = self.check(v, a)
                checks.append(cache.get(key, dict(feasible=False, reason='invalid_mask')) if mask[i] else dict(feasible=False, reason='invalid_mask'))
            selected = best_slot(choices, mask, probs, [r['feasible'] for r in checks])
            self.last = dict(intervened=True, robust_candidates_examined=sum((bool(x) for x in mask)), empty=selected is None, distinct_feasible=len({tuple(transport.identity(a)) for (i, a) in enumerate(choices) if mask[i] and checks[i]['feasible']}), selected_slot=selected)
            result = (self.recover(v, proposed) if selected is None else self.tag(v, choices[selected], checks[selected], 'optimized'), proof)
        self.optimization_ns.append(time.perf_counter_ns() - started)
        return result

    def transform(self, v, a):
        proof = self.check(v, a)
        return (self.tag(v, a, proof, 'rematch') if proof['feasible'] else self.recover(v, a), proof)
