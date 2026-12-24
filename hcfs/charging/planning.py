"""Finite-horizon station planning and executable power bounds."""
from dataclasses import dataclass, replace
import struct
from math import isfinite
from time import perf_counter
import warnings
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_array
DT = 60
HOUR = DT / 3600
CHI = 0.8

@dataclass(frozen=True)
class Vehicle:
    id: int
    energy: float
    target: float
    deadline: int
    arrival_energy: float
    pmax: float = 50.0
    eta: float = 0.9
    floor: float = 12.0
    battery: float = 60.0
    soc_max: float = 0.9

@dataclass(frozen=True)
class Station:
    now: int
    ports: int
    cap: float
    queue: tuple = ()

    @property
    def horizon(self):
        return max((v.deadline - self.now for v in self.queue), default=0)

@dataclass(frozen=True)
class Certificate:
    states: tuple
    actions: tuple
    grid_cost: float

@dataclass(frozen=True)
class Result:
    status: str
    model: str
    detail: str
    cert: Certificate | None = None
    solver_ms: float = 0.0
    verify_ms: float = 0.0
    total_ms: float = 0.0
    variables: int = 0
    binaries: int = 0
    constraints: int = 0
    objective: float | None = None
    backend_status: int | None = None
    command_changes: tuple = ()
    timing: tuple = ()

class Invalid(Exception):
    pass

def check(condition, message):
    if not condition:
        raise Invalid(message)

def prepare(s):
    check(type(s.now) is int and s.now >= 0 and (type(s.ports) is int) and (s.ports > 0) and isfinite(s.cap) and (s.cap > 0), 'station input')
    check(len({v.id for v in s.queue}) == len(s.queue), 'duplicate contract')
    for v in s.queue:
        check(all(map(isfinite, (v.energy, v.target, v.arrival_energy, v.eta, v.pmax, v.floor, v.battery, v.soc_max))) and 0 < v.arrival_energy <= v.energy <= v.battery * v.soc_max <= v.battery and (0 < v.target <= v.battery * v.soc_max) and (0 <= v.floor <= v.battery) and (0 < v.eta <= 1) and (v.pmax > 0) and (type(v.deadline) is int), f'invalid contract {v.id}')
    s = replace(s, queue=tuple((v for v in s.queue if v.energy < v.target)))
    check(all((v.deadline > s.now for v in s.queue)), 'strict deadline already missed')
    return s

def rate(v, s):
    return min(v.pmax, CHI * s.cap / s.ports)

def expected_plan(s, powers, tariffs):
    """Independent execution-facing verifier. No solver matrices are read."""
    check(len(powers) == s.horizon and len(tariffs) >= s.now + s.horizon, 'full horizon')
    (states, actions) = ([s], [])
    cost = 0.0
    for commands in powers:
        now = s.now
        check(isfinite(tariffs[now]), 'tariff')
        expected = tuple((v.id for v in s.queue))
        check(tuple(commands) == expected, 'command queue/order')
        next_queue = []
        total = 0.0
        for (pos, v) in enumerate(s.queue):
            p = commands[v.id]
            check(isfinite(p) and 0 <= p <= v.pmax, f'individual cap {now}/{v.id}')
            check(pos < s.ports or p == 0, f'FCFS port {now}/{v.id}')
            check(p <= (v.target - v.energy) / (v.eta * HOUR), f'execution clips command {now}/{v.id}')
            total += p
            after = min(v.target, max(0.0, min(v.battery, v.energy + v.eta * p * HOUR)))
            lower = max(min(v.floor, v.arrival_energy), v.target - v.eta * rate(v, s) * ((v.deadline - now - 1) * DT / 3600.0))
            check(lower <= after <= v.target, f'DEB/energy {now}/{v.id}')
            check(now + 1 < v.deadline or after >= v.target, f'strict deadline {now}/{v.id}')
            if after < v.target:
                next_queue.append(replace(v, energy=after))
        check(total <= s.cap, f'transformer {now}')
        cost += tariffs[now] * HOUR * total
        s = replace(s, now=now + 1, queue=tuple(next_queue))
        states.append(s)
        actions.append(tuple(commands.items()))
    check(not s.queue, 'unfinished at horizon')
    return Certificate(tuple(states), tuple(actions), cost)

def least_executable_power(v, energy, power, cap, required):
    """Smallest binary64 power at or above power meeting the exact boundary."""

    def reaches(candidate):
        return energy + v.eta * candidate * HOUR >= required
    if reaches(power):
        return power
    check(reaches(cap), f'exact boundary unreachable at executable cap for vehicle {v.id}')
    lo = struct.unpack('>Q', struct.pack('>d', power))[0]
    hi = struct.unpack('>Q', struct.pack('>d', cap))[0]
    while hi - lo > 1:
        middle = (lo + hi) // 2
        candidate = struct.unpack('>d', struct.pack('>Q', middle))[0]
        if reaches(candidate):
            hi = middle
        else:
            lo = middle
    return struct.unpack('>d', struct.pack('>Q', hi))[0]

def materialize_commands(s, raw_rows, tariffs, fixed=None, *, planned_ready, timing=None):
    """Compile continuous commands, preserving strict execution constraints."""
    energies = {v.id: v.energy for v in s.queue}
    (commands, changes) = ([], [])
    for (k, raw) in enumerate(raw_rows):
        boundary = {}
        used = 0.0
        eligible = [v.id for v in s.queue if energies[v.id] < v.target][:s.ports]
        for (v, proposed) in zip(s.queue, raw):
            proposed = float(proposed)
            energy = energies[v.id]
            if energy >= v.target:
                if proposed != 0.0:
                    changes.append((k, v.id, proposed, 0.0, 'already_released'))
                continue
            allowed = v.id in eligible and (fixed is None or v.id in fixed[k])
            check(allowed or proposed <= 0.0, f'nonzero queue command {k}/{v.id}; active={eligible}')
            cap = min(v.pmax, (v.target - energy) / (v.eta * HOUR), max(0.0, s.cap - used)) if allowed else 0.0
            power = max(0.0, min(proposed, cap))
            remaining_hours = max(0, v.deadline - s.now - k - 1) * DT / 3600.0
            lower = max(min(v.floor, v.arrival_energy), v.target - v.eta * rate(v, s) * remaining_hours)
            required = v.target if v.id in planned_ready[k] else lower
            chosen = least_executable_power(v, energy, power, cap, required)
            if chosen != proposed:
                reason = 'exact_boundary' if chosen > power else 'executable_power_cap'
                changes.append((k, v.id, proposed, chosen, reason))
            energies[v.id] = min(v.target, energy + v.eta * chosen * HOUR)
            boundary[v.id] = chosen
            used += chosen
        commands.append(boundary)
    verification_start = perf_counter()
    cert = expected_plan(s, commands, tariffs)
    if timing is not None:
        timing['constraint_verify_ms'] = 1000 * (perf_counter() - verification_start)
    if fixed is not None:
        for (state, occupancy) in zip(cert.states, fixed):
            check(tuple((v.id for v in state.queue[:state.ports])) == tuple(occupancy), f'fixed FCFS occupancy disagrees at {state.now}')
    return (cert, tuple(changes))

def solve(s, tariffs, *, time_limit=4.0, fixed=None, backend=None, presolve=True, accept_timed_incumbent=False):
    started = perf_counter()
    try:
        return _solve(prepare(s), tariffs, time_limit, fixed, backend, started, presolve, accept_timed_incumbent)
    except Invalid as exc:
        return Result('INVALID_STATE', '', str(exc), total_ms=(perf_counter() - started) * 1000)

def _solve(s, tariffs, time_limit, fixed, backend, started, presolve, accept_timed_incumbent):
    (n, h) = (len(s.queue), s.horizon)
    if not n:
        return Result('OPTIMAL', 'EMPTY', '', expected_plan(s, (), tariffs), objective=0.0)
    check(len(tariffs) >= s.now + h and all((isfinite(x) for x in tariffs[s.now:s.now + h])), 'tariff horizon missing')
    if fixed is not None:
        check(len(fixed) == h and all((len(row) <= s.ports and set(row) <= {v.id for v in s.queue} for row in fixed)), 'invalid fixed port mask')
    use_mip = n > s.ports and fixed is None
    mode = 'MILP' if use_mip else 'LP_FIXED' if fixed is not None else 'LP'
    base = n * h
    energy_count = n * (h + 1)
    binary_count = n * (h + 1) + max(0, n - s.ports) * h if use_mip else 0
    size = base + energy_count + binary_count

    def p(i, k):
        return i * h + k

    def e(i, k):
        return base + i * (h + 1) + k

    def y(i, k):
        return base + energy_count + i * (h + 1) + k
    (obj, lo, hi) = (np.zeros(size), np.zeros(size), np.ones(size))
    integers = np.zeros(size, dtype=np.uint8)
    integers[base + energy_count:] = 1
    (eq, eq_rhs, ub, ub_rhs) = ([], [], [], [])
    for (i, v) in enumerate(s.queue):
        demand = v.target - v.energy
        for k in range(h + 1):
            hi[e(i, k)] = 0.0 if k == 0 else demand
            if k:
                left = max(0, v.deadline - s.now - k)
                lo[e(i, k)] = max(0.0, min(v.floor, v.arrival_energy) - v.energy, demand - v.eta * rate(v, s) * left * HOUR)
            if use_mip:
                if k == 0:
                    hi[y(i, k)] = 0
                if s.now + k >= v.deadline:
                    lo[y(i, k)] = 1
                ub.append([(y(i, k), demand), (e(i, k), -1.0)])
                ub_rhs.append(0.0)
        for k in range(h):
            j = p(i, k)
            obj[j] = tariffs[s.now + k] * HOUR
            hi[j] = v.pmax if fixed is None or v.id in fixed[k] else 0.0
            eq.append([(e(i, k + 1), 1.0), (e(i, k), -1.0), (j, -v.eta * HOUR)])
            eq_rhs.append(0.0)
            if use_mip:
                ub.extend([[(y(i, k), 1.0), (y(i, k + 1), -1.0)], [(j, 1.0), (y(i, k), v.pmax)]])
                ub_rhs.extend([0.0, v.pmax])
                if i >= s.ports:
                    a = base + 2 * energy_count + (i - s.ports) * h + k
                    ub.extend([[(j, 1.0), (a, -v.pmax)], [(a, float(i)), *((y(l, k), -1.0) for l in range(i))]])
                    ub_rhs.extend([0.0, s.ports - 1])
    for k in range(h):
        ub.append([(p(i, k), 1.0) for i in range(n)])
        ub_rhs.append(s.cap)

    def sparse(rows):
        triples = [(i, j, a) for (i, row) in enumerate(rows) for (j, a) in row]
        (ii, jj, aa) = zip(*triples)
        return coo_array((aa, (ii, jj)), shape=(len(rows), size)).tocsc()
    (equality, upper) = (sparse(eq), sparse(ub))
    solver_started = perf_counter()
    options = {'time_limit': time_limit, 'threads': 1, 'presolve': presolve}
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Unrecognized options detected.*')
            if backend:
                result = backend()
            elif use_mip:
                result = milp(obj, integrality=integers, bounds=Bounds(lo, hi), constraints=(LinearConstraint(equality, eq_rhs, eq_rhs), LinearConstraint(upper, -np.inf, ub_rhs)), options=dict(options, mip_rel_gap=0.0, mip_feasibility_tolerance=1e-09))
            else:
                result = linprog(obj, A_eq=equality, b_eq=eq_rhs, A_ub=upper, b_ub=ub_rhs, bounds=list(zip(lo, hi)), method='highs', options=dict(options, primal_feasibility_tolerance=1e-09))
    except Exception as exc:
        return Result('NUMERICAL_UNRESOLVED', mode, repr(exc), solver_ms=(perf_counter() - solver_started) * 1000, total_ms=(perf_counter() - started) * 1000, variables=size, binaries=binary_count, constraints=len(eq) + len(ub))
    solver_ms = (perf_counter() - solver_started) * 1000
    verification_started = perf_counter()
    (cert, objective, changes) = (None, None, ())
    timing = {'build_ms': 1000 * (solver_started - started), 'constraint_verify_ms': 0.0}
    message = str(result.message)
    if result.status == 2:
        status = 'FIXED_SCHEDULE_INFEASIBLE' if fixed is not None else 'MODEL_INFEASIBLE'
    elif result.status == 1 and (not (accept_timed_incumbent and result.x is not None and (np.shape(result.x) == (size,)) and np.isfinite(result.x).all())):
        status = 'TIMEOUT' if 'time' in message.lower() else 'LIMIT_UNKNOWN'
    elif result.status not in (0, 1) or result.x is None or np.shape(result.x) != (size,) or (not np.isfinite(result.x).all()):
        status = 'NUMERICAL_UNRESOLVED'
    else:
        status = 'OPTIMAL' if result.status == 0 else 'LIMIT_VERIFIED'
        objective = float(np.dot(obj, result.x))
        try:
            rows = [[result.x[p(i, k)] for i in range(n)] for k in range(h)]
            planned_ready = [{v.id for (i, v) in enumerate(s.queue) if result.x[e(i, k + 1)] >= v.target - v.energy or (use_mip and result.x[y(i, k + 1)] == 1.0)} for k in range(h)]
            (cert, changes) = materialize_commands(s, rows, tariffs, fixed, planned_ready=planned_ready, timing=timing)
        except Invalid as exc:
            (status, message) = ('NUMERICAL_UNRESOLVED', str(exc))
    verification_ms = 1000 * (perf_counter() - verification_started)
    timing['correction_ms'] = verification_ms - timing['constraint_verify_ms']
    return Result(status, mode, message, cert, solver_ms, verification_ms, (perf_counter() - started) * 1000, size, binary_count, len(eq) + len(ub), objective, int(result.status), changes, tuple(timing.items()))

def independent_execution(s, action):
    """Station-only execution adapter. Execute the exact verified power tuple."""
    check(tuple((v.id for v in s.queue)) == tuple((i for (i, _) in action)), 'execution state/order')
    (queue, aggregate) = ([], 0.0)
    for (pos, (v, (_, command))) in enumerate(zip(s.queue, action)):
        pc = min(max(command, 0.0), v.pmax, max(0.0, (v.target - v.energy) / (v.eta * HOUR))) if pos < s.ports else 0.0
        check(pc == command, 'execution differs from certified power')
        aggregate += pc
        energy = max(0.0, min(v.battery, v.energy + v.eta * pc * HOUR))
        energy = min(energy, v.target)
        if energy < v.target:
            queue.append(replace(v, energy=energy))
    check(aggregate <= s.cap, 'execution station limit')
    return replace(s, now=s.now + 1, queue=tuple(queue))

class Controller:
    """Single-station transaction and exact snapshot/first-step binding."""

    def __init__(self, station, tariff):
        self.station = prepare(station)
        self.tariff = tuple(tariff)
        self.cert = expected_plan(self.station, (), self.tariff) if not self.station.queue else None

    def replan(self, **options):
        result = solve(self.station, self.tariff, **options)
        if result.cert is not None:
            (self.station, self.cert) = (result.cert.states[0], result.cert)
        return result

    def admit(self, request, **options):
        if self.cert is None or self.cert.states[0] != self.station:
            return Result('UNCERTIFIED_STATE', '', 'restore incumbent plan first')
        if any((v.id == request.id for v in self.station.queue)):
            return Result('INVALID_STATE', '', 'duplicate contract')
        result = solve(replace(self.station, queue=self.station.queue + (request,)), self.tariff, **options)
        if result.cert is not None:
            (self.station, self.cert) = (result.cert.states[0], result.cert)
        return result

    def observe(self, station):
        self.station = station
        if self.cert is not None and self.cert.states[0] != station:
            self.cert = None

    def tick(self, *, perturb=None, **options):
        check(self.cert is not None and self.cert.states[0] == self.station and self.cert.actions, 'no executable certified action')
        predicted_next = self.cert.states[1]
        tail = self.cert.actions[1:]
        observed = independent_execution(self.station, self.cert.actions[0])
        if perturb:
            observed = perturb(observed)
        self.station = observed
        self.cert = None
        preserved = observed == predicted_next
        if preserved:
            h = observed.horizon
            suffix = expected_plan(observed, tuple((dict(p) for p in tail[:h])), self.tariff)
            self.cert = suffix
        result = self.replan(**options)
        return (preserved, result)
