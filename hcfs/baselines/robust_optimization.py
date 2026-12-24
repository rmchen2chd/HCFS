"""Robust action selection with continuation-value ranking."""
import time
from hcfs.baselines.robust_filter import RobustActionFilter as RAOFilter
from hcfs.baselines.execution import identity
from hcfs.baselines.continuation import ContinuationValue

class RobustOptimizationFilter(RAOFilter):

    def __init__(self, env, q, native, p, profile):
        super().__init__(env, q, native, p)
        self.economics = ContinuationValue(env, p, profile)
        self.last_candidates = []
        self.utility_log = {}

    def rank(self, v, choices, mask):
        cache = {}
        rows = []
        best = {}
        for (i, a) in enumerate(choices):
            if not mask[i]:
                rows.append(dict(slot=i, valid=False, robust_feasible=False, utility=None))
                continue
            key = tuple(identity(a))
            if key not in cache:
                proof = self.check(v, a)
                u = self.economics.evaluate(v, a) if proof['feasible'] else dict(eligible=False, reason='robust_infeasible', utility_usd=None)
                cache[key] = (proof, u)
            (proof, u) = cache[key]
            row = dict(slot=i, action=identity(a), valid=True, robust_feasible=bool(proof['feasible']), proof=proof, utility=u)
            rows.append(row)
            if proof['feasible'] and u['eligible']:
                value = float(u['utility_usd'])
                candidate = (-value, i)
                if key not in best or candidate < best[key][0]:
                    best[key] = (candidate, i)
        slot = min((item for item in best.values()), default=None, key=lambda x: x[0])
        return (None if slot is None else slot[1], rows)

    def optimize(self, v, proposed, choices, mask, probs):
        start = time.perf_counter_ns()
        proof = self.check(v, proposed)
        self.last_candidates = []
        if proof['feasible']:
            out = self.tag(v, proposed, proof, 'proposed')
            self.last = dict(intervened=False, robust_candidates_examined=1, empty=False, selected_slot=proposed.get('_slot_idx'), distinct_feasible=None)
        else:
            (selected, rows) = self.rank(v, choices, mask)
            self.last_candidates = rows
            self.last = dict(intervened=True, robust_candidates_examined=sum((bool(x) for x in mask)), empty=selected is None, selected_slot=selected, distinct_feasible=len({tuple(r['action']) for r in rows if r['valid'] and r['robust_feasible']}))
            out = self.recover(v, proposed) if selected is None else self.tag(v, choices[selected], rows[selected]['proof'], 'optimized')
        self.utility_log[int(v['id'])] = self.last_candidates
        self.optimization_ns.append(time.perf_counter_ns() - start)
        return (out, proof)
