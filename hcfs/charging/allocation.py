"""Deterministic joint charging-plan construction and cost selection."""
from dataclasses import dataclass
from math import fsum, isfinite, nextafter
from time import perf_counter
from types import SimpleNamespace
from hcfs.charging.certificates import model_signature, stable_digest, state_mismatch
from hcfs.charging.verification import verify_certificate
from hcfs.charging.scheduler import BatteryParams, DEBStationScheduler, StationParams
from hcfs.charging.planning import DT, Invalid, least_executable_power
STRATEGIES = ('Baseline', 'Deadline-Urgency', 'Tariff-Aware')
NUMERIC = 'binary64-hours-v1'

class PlanningFailure(ValueError):
    pass

@dataclass
class Candidate:
    strategy: str
    generation: str
    status: str
    reason: str
    cert: dict | None
    runtime_ms: float
    verify_ms: float = 0.0
    trials: tuple = ()
    generation_ms: float = 0.0
    score_ms: float = 0.0
    selection_ms: float = 0.0

@dataclass(frozen=True)
class Tariff:
    """Known grid purchase prices, starting at the current fine boundary."""
    start: float
    dt: int
    prices: tuple

    @classmethod
    def create(cls, start, dt, horizon, price, prices=None):
        if dt <= 0 or not isfinite(start) or start < 0 or start % dt:
            raise PlanningFailure('unaligned planning clock')
        values = (float(price),) * horizon if prices is None else tuple(map(float, prices))
        if len(values) != horizon or not all(map(isfinite, values)):
            raise PlanningFailure('incomplete or nonfinite forward tariff')
        return cls(start, dt, values)

    def index(self, t):
        elapsed = t - self.start
        if elapsed < 0 or elapsed % self.dt:
            raise PlanningFailure('unaligned tariff index')
        k = int(elapsed // self.dt)
        if not 0 <= k < len(self.prices):
            raise PlanningFailure('tariff index outside known horizon')
        return k

    def can_defer(self, t, deadline, mode):
        k = self.index(t)
        end = int((deadline - self.start) // self.dt)
        price = self.prices[k]
        if mode == 'peak' and price != max(self.prices):
            return False
        return any((later < price for later in self.prices[k + 1:end]))

def _start(pack, sig, t, prices):
    dt = sig['dt_seconds']
    station = pack['station_params']
    if dt != DT:
        raise PlanningFailure('unsupported R4-C2 numerical-contract fine interval')
    if station['n_ports'] <= 0 or not isfinite(station['P_cs_max']) or station['P_cs_max'] <= 0:
        raise PlanningFailure('unavailable station resources')
    horizon = 0
    rows = pack['vehicles']
    if pack['queue_order'] != [r['id'] for r in rows] or len(set(pack['queue_order'])) != len(rows):
        raise PlanningFailure('unbound ordered queue')
    for row in rows:
        if row['t_now'] != t:
            raise PlanningFailure('unbound initial clock')
        if row['E'] < row['E_tar']:
            delta = row['T_dep'] - t
            if not isfinite(delta) or delta <= 0 or delta % dt:
                raise PlanningFailure('invalid remaining strict deadline')
            horizon = max(horizon, int(delta // dt))
    return Tariff.create(t, dt, horizon, pack['station_params']['price_buy'], prices)

def _native(pack, sig):
    ports = sig['n_ports']
    scheduler = DEBStationScheduler(dt_seconds=sig['dt_seconds'], ports=ports, max_active=ports, extra_buffer_kappa=sig['extra_buffer_kappa'], deb_power_chi=sig['deb_power_chi'], proactive_to_target=sig['proactive_to_target'])
    vehicles = [dict(r, batt=BatteryParams(**r['batt'])) for r in pack['vehicles']]
    return (scheduler, vehicles, StationParams(**pack['station_params']))

def _baseline_source(scheduler, vehicles, station):
    trace = {}
    if not scheduler.check_horizon_feasible(vehicles, station, trace_out=trace):
        raise PlanningFailure(scheduler.last_feasibility_report['rejection_reason'])
    return iter(trace['steps'])

def _successor(row, power, dt):
    b = row['batt']
    energy = max(0.0, min(b['B'], row['E'] + b['eta_c'] * power * (dt / 3600.0)))
    return min(row['E_tar'], energy)

def _urgent(scheduler, queue, station, tariff, t, mode):
    active = scheduler._active_prefix(queue, station)
    (alloc, caps, order, eligible) = ([], [], [], [])
    hours = tariff.dt / 3600.0
    for (pos, row) in enumerate(active):
        b = row['batt']
        pmax = scheduler._vehicle_pmax(row, b)
        peff = scheduler._vehicle_peff(row, b, station)
        (energy, target, deadline) = (row['E'], row['E_tar'], row['T_dep'])
        (low, high) = scheduler.strict_deb_bounds(energy, t, deadline, target, b, row['E_min'], peff)
        denom = b.eta_c * hours
        physical_cap = min(pmax, station.P_cs_max, max(0.0, (min(high, target) - energy) / denom))
        proposed = min(physical_cap, max(0.0, (low - energy) / denom))
        required = least_executable_power(SimpleNamespace(eta=b.eta_c, id=row['id']), energy, proposed, physical_cap, low)
        if not scheduler.proactive_to_target:
            buffer = min(target, low + scheduler.extra_buffer_kappa * max(0.0, target - low))
            physical_cap = min(physical_cap, max(required, (buffer - energy) / denom))
        slack = deadline - t - (target - energy) * 3600.0 / (b.eta_c * min(pmax, station.P_cs_max))
        alloc.append(required)
        caps.append(physical_cap)
        order.append((slack, pos))
        eligible.append(not mode or not tariff.can_defer(t, deadline, mode))
    if sum(alloc) > station.P_cs_max:
        raise PlanningFailure('required_transformer_capacity')
    for (_, k) in sorted(order):
        if not eligible[k] and mode != 'half':
            continue
        leftover = station.P_cs_max - sum(alloc)
        extra = leftover if eligible[k] else leftover * 0.5
        old = alloc[k]
        proposal = min(caps[k], old + extra)
        alloc[k] = proposal
        if sum(alloc) > station.P_cs_max:
            alloc[k] = max(old, nextafter(proposal - (sum(alloc) - station.P_cs_max), 0.0))
            if sum(alloc) > station.P_cs_max:
                alloc[k] = old
    return {str(row['id']): alloc[k] if k < len(alloc) else 0.0 for (k, row) in enumerate(queue)}

def _plan(pack, sig, tariff, strategy, mode=None):
    (scheduler, vehicles, station) = _native(pack, sig)
    raw = _baseline_source(scheduler, vehicles, station) if strategy == STRATEGIES[0] else None
    initial = pack['vehicles']
    queue = [row for row in initial if row['E'] < row['E_tar']]
    steps = []
    records = {v['id']: v['batt'] for v in vehicles}
    for k in range(len(tariff.prices)):
        if not queue:
            break
        t = tariff.start + k * tariff.dt
        end = t + tariff.dt
        ports = station.n_ports
        ids = [r['id'] for r in queue]
        station.queue_len = len(ids)
        station.n_serviceable = min(ports, len(ids))
        if raw is not None:
            entry = next(raw, None)
            if entry is None or entry['t_start'] != t or [r['id'] for r in entry['before']] != ids:
                raise PlanningFailure('legacy_trajectory_queue_or_clock_mismatch')
            powers = entry['powers']
        else:
            active_rows = [dict(row, batt=records[row['id']]) for row in queue]
            powers = _urgent(scheduler, active_rows, station, tariff, t, mode)
        energy = {str(row['id']): _successor(row, powers[str(row['id'])], tariff.dt) for row in queue}
        released = [row['id'] for row in queue if energy[str(row['id'])] >= row['E_tar']]
        released_set = set(released)
        after = [dict(row, E=energy[str(row['id'])], t_now=end) for row in queue if row['id'] not in released_set]
        steps.append(dict(t_start=t, t_end=end, before=queue, powers=powers, station=dict(pack['station_params'], queue_len=len(ids), n_serviceable=min(ports, len(ids))), port_vehicle_ids=ids[:ports], energy_after=energy, released_ids=released, queue_after_ids=[row['id'] for row in after]))
        queue = after
        if any((row['T_dep'] <= end for row in queue)):
            raise PlanningFailure('strict_departure_deficit')
    if queue or (raw is not None and next(raw, None) is not None):
        raise PlanningFailure('incomplete_or_surplus_legacy_commands')
    return dict(numeric_contract=NUMERIC, station_id=sig['station_id'], initial_time_sec=tariff.start, model_signature=sig, model_digest=stable_digest(sig), snapshot_digest=stable_digest(pack), station=pack['station_params'], price_buy=pack['station_params']['price_buy'], initial=initial, dt_seconds=tariff.dt, deb_power_chi=sig['deb_power_chi'], steps=steps, initial_released_ids=[row['id'] for row in initial if row['E'] >= row['E_tar']])

def grid_load(cert, horizon):
    powers = tuple((fsum(step['powers'].values()) for step in cert['steps']))
    if len(powers) > horizon:
        raise PlanningFailure('cost horizon does not cover certificate')
    return powers + (0.0,) * (horizon - len(powers))

def grid_cost(cert, tariff):
    return fsum((tariff.dt / 3600.0 * p * c for (p, c) in zip(grid_load(cert, len(tariff.prices)), tariff.prices)))

def _verify(cert, pack, sig, t):
    if cert['snapshot_digest'] != stable_digest(pack) or cert['initial'] != pack['vehicles']:
        return dict(status='INVALID', reason='candidate_snapshot_mismatch')
    why = state_mismatch(cert, 0, pack, t, sig, initial=True)
    if why:
        return dict(status='INVALID', reason=why)
    return verify_certificate(cert)

def _run(pack, sig, tariff, strategy, mode=None, witness=None):
    started = perf_counter()
    try:
        cert = dict(witness) if witness is not None else _plan(pack, sig, tariff, strategy, mode)
    except (PlanningFailure, Invalid) as exc:
        elapsed = 1000 * (perf_counter() - started)
        return Candidate(strategy, 'FAILED', 'NOT_RUN', str(exc), None, elapsed, generation_ms=elapsed)
    checked = perf_counter()
    generation_ms = 1000 * (checked - started)
    verdict = _verify(cert, pack, sig, tariff.start)
    scored = perf_counter()
    verify_ms = 1000 * (scored - checked)
    if verdict['status'] != 'VALID':
        return Candidate(strategy, 'COMPLETE', verdict['status'], verdict['reason'], None, 1000 * (scored - started), verify_ms, generation_ms=generation_ms)
    cert.update(strategy=strategy, grid_cost=grid_cost(cert, tariff), future_prices=tariff.prices, tariff_start_sec=tariff.start, construction_mode=mode or ('anchor' if witness is not None else 'native'))
    ended = perf_counter()
    return Candidate(strategy, 'COMPLETE', 'VALID', verdict['reason'], cert, 1000 * (ended - started), verify_ms, generation_ms=generation_ms, score_ms=1000 * (ended - scored))

def select(candidates):
    feasible = [c for c in candidates if c.status == 'VALID' and c.cert is not None]
    return min(feasible, key=lambda c: (c.cert['grid_cost'], STRATEGIES.index(c.strategy)), default=None)

def tariff_candidate(pack, sig, tariff, anchor, *, modes=('all', 'peak', 'half')):
    started = perf_counter()
    trials = []
    if len(set(tariff.prices)) > 1:
        trials = [_run(pack, sig, tariff, STRATEGIES[2], mode) for mode in modes]
    picked = perf_counter()
    best = min((c for c in trials if c.cert is not None), key=lambda c: c.cert['grid_cost'], default=None)
    use_anchor = anchor is not None and (best is None or anchor.cert['grid_cost'] <= best.cert['grid_cost'])
    selection_ms = 1000 * (perf_counter() - picked)
    recheck = _run(pack, sig, tariff, STRATEGIES[2], witness=anchor.cert) if use_anchor else None
    if recheck is not None:
        best = recheck
    if best is None:
        best = Candidate(STRATEGIES[2], 'FAILED', 'NOT_RUN', 'no_verified_tariff_trial_or_anchor', None, 0.0)
    best.trials = tuple((dict(mode=mode, generation=c.generation, status=c.status, reason=c.reason, cost=c.cert['grid_cost'] if c.cert else None, generation_ms=c.generation_ms, verify_ms=c.verify_ms) for (mode, c) in zip(modes, trials)))
    spent = trials + ([recheck] if recheck is not None else [])
    best.verify_ms = sum((c.verify_ms for c in spent))
    best.generation_ms = sum((c.generation_ms for c in spent))
    best.score_ms = sum((c.score_ms for c in spent))
    best.selection_ms = selection_ms
    best.runtime_ms = 1000 * (perf_counter() - started)
    return best

def evaluate(pack, sig, t, prices=None, *, baseline_only=False):
    tariff = _start(pack, sig, t, prices)
    baseline = _run(pack, sig, tariff, STRATEGIES[0])
    if baseline_only:
        return (tariff, (baseline,), select((baseline,)))
    urgent = _run(pack, sig, tariff, STRATEGIES[1])
    anchor = select((baseline, urgent))
    candidates = (baseline, urgent, tariff_candidate(pack, sig, tariff, anchor))
    return (tariff, candidates, select(candidates))

def build(env, sid, t, pack, phase):
    start = perf_counter()
    try:
        (_, candidates, selected) = evaluate(pack, model_signature(env, sid), t)
    except (PlanningFailure, ArithmeticError, TypeError, KeyError) as exc:
        return (dict(status='INVALID_STATE', reason=str(exc)), None)
    env.r4c2_metrics.append(dict(phase=phase, station=sid, total_ms=1000 * (perf_counter() - start), strategy=selected.strategy if selected else '', cost=selected.cert['grid_cost'] if selected else None, candidates=[dict(strategy=c.strategy, generation=c.generation, status=c.status, reason=c.reason, verify_ms=c.verify_ms, trials=c.trials) for c in candidates]))
    if selected is None:
        return (dict(status='NO_VERIFIED_PLAN', reason='all deterministic candidates unverified'), None)
    return (dict(status='VALID', reason=selected.strategy), selected.cert)
