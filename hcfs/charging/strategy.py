"""Bounded selection among verified charging-plan strategies."""
from dataclasses import dataclass
from math import fsum, isfinite
from time import perf_counter
import hcfs.charging.allocation as core
from hcfs.charging.certificates import model_signature
(BASE, URGENCY, TARIFF) = core.STRATEGIES
VARIANTS = ('baseline_only', 'always_three', 'baseline_first', 'feasibility_first', 'evidence_guided')

@dataclass
class Decision:
    status: str
    tariff_class: str
    tariff: core.Tariff
    selected: core.Candidate | None
    candidates: tuple
    skipped: dict
    routing_ms: float
    generation_ms: float
    verification_ms: float
    selection_ms: float
    planning_ms: float

class Expired(Exception):
    pass

def _contention_possible(pack, sig):
    if not sig['proactive_to_target']:
        return True
    limits = sorted((row['batt']['P_c_max'] for row in pack['vehicles'] if row['E'] < row['E_tar']), reverse=True)
    return fsum(limits[:sig['n_ports']]) > sig['capacity_kw']

def evaluate(pack, sig, t, variant, prices=None, *, budget_sec=None):
    if variant not in VARIANTS:
        raise ValueError(f'unknown charging variant {variant!r}')
    started = perf_counter()
    if budget_sec is not None and (not isfinite(budget_sec) or budget_sec < 0.0):
        raise ValueError('invalid cooperative planning budget')
    tariff = core._start(pack, sig, t, prices)
    different = len(set(tariff.prices))
    varying = different > 1
    (candidates, skipped) = ([], {})
    selection_time = 0.0

    def guard():
        if budget_sec is not None and perf_counter() - started >= budget_sec:
            raise Expired()

    def pick():
        nonlocal selection_time
        stamp = perf_counter()
        result = core.select(candidates)
        selection_time += 1000 * (perf_counter() - stamp)
        return result

    def run(strategy, modes=('all', 'peak', 'half')):
        guard()
        if strategy == TARIFF:
            anchor = pick()
            c = core.tariff_candidate(pack, sig, tariff, anchor, modes=modes)
        else:
            c = core._run(pack, sig, tariff, strategy)
        candidates.append(c)
        guard()
        return c.cert is not None and c.status == 'VALID'
    (selected, status) = (None, 'NO_VERIFIED_PLAN')
    try:
        baseline = run(BASE)
        if variant == 'baseline_only':
            skipped.update({URGENCY: 'baseline_only', TARIFF: 'baseline_only'})
        elif variant == 'always_three':
            run(URGENCY)
            run(TARIFF)
        elif variant == 'baseline_first':
            if varying:
                shifted = run(TARIFF)
                if baseline or shifted:
                    skipped[URGENCY] = 'varying_baseline_or_tariff_verified'
                else:
                    run(URGENCY)
            elif baseline:
                skipped.update({URGENCY: 'flat_verified_baseline', TARIFF: 'flat_verified_baseline'})
            elif run(URGENCY):
                skipped[TARIFF] = 'flat_tariff_only_reverifies_same_recovery_anchor'
            else:
                run(TARIFF)
        elif variant == 'feasibility_first':
            urgent = run(URGENCY)
            if varying or not (baseline or urgent):
                run(TARIFF)
            else:
                skipped[TARIFF] = 'flat_tariff_only_reverifies_best_anchor'
        elif varying:
            run(URGENCY)
            if all((a <= b for (a, b) in zip(tariff.prices, tariff.prices[1:]))):
                skipped[TARIFF] = 'nondecreasing_tariff_has_no_cheaper_future_slot'
            else:
                run(TARIFF, modes=('all', 'half') if different == 2 else ('all', 'peak', 'half'))
        else:
            if baseline and (not _contention_possible(pack, sig)):
                skipped[URGENCY] = 'flat_verified_baseline_no_power_contention'
            else:
                run(URGENCY)
            skipped[TARIFF] = 'flat_tariff_has_no_independent_trial'
        selected = pick()
        guard()
        if selected is not None:
            status = 'VALID'
    except Expired:
        (selected, status) = (None, 'TIMEOUT')
        for name in core.STRATEGIES:
            if name not in skipped and (not any((c.strategy == name for c in candidates))):
                skipped[name] = 'cooperative_budget_expired'
    generation = sum((c.generation_ms for c in candidates))
    verification = sum((c.verify_ms for c in candidates))
    selection_time += sum((c.score_ms + c.selection_ms for c in candidates))
    elapsed = 1000 * (perf_counter() - started)
    routing = elapsed - generation - verification - selection_time
    return Decision(status, 'time_varying' if varying else 'flat', tariff, selected, tuple(candidates), skipped, routing, generation, verification, selection_time, elapsed)

def build(env, sid, t, pack, phase):
    variant = getattr(env, 'adaptive_strategy_variant', None)
    if variant is None:
        return core.build(env, sid, t, pack, phase)
    try:
        result = evaluate(pack, model_signature(env, sid), t, variant, budget_sec=env.r4c2_solve_budget_sec)
    except (core.PlanningFailure, ArithmeticError, TypeError, KeyError, ValueError) as exc:
        return (dict(status='INVALID_STATE', reason=str(exc)), None)
    selected = result.selected
    env.r4c2_metrics.append(dict(phase=phase, station=sid, status=result.status, variant=variant, total_ms=result.planning_ms, strategy=selected.strategy if selected else '', cost=selected.cert['grid_cost'] if selected else None, skipped=result.skipped, routing_ms=result.routing_ms, generation_ms=result.generation_ms, verification_ms=result.verification_ms, selection_ms=result.selection_ms, candidates=[dict(strategy=c.strategy, generation=c.generation, status=c.status, reason=c.reason, cost=c.cert['grid_cost'] if c.cert is not None else None, generation_ms=c.generation_ms, verify_ms=c.verify_ms, trials=c.trials) for c in result.candidates]))
    if selected is None:
        return (dict(status=result.status, reason='no verified selection within budget'), None)
    return (dict(status=result.status, reason=selected.strategy), selected.cert)
