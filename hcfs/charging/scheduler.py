"""Dynamic energy boundaries and station power scheduling."""
from __future__ import annotations
import copy
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

@dataclass
class BatteryParams:
    B: float
    s_min: float = 0.1
    s_max: float = 0.9
    eta_c: float = 1.0
    eta_d: float = 1.0
    P_c_max: float = 200.0
    P_d_max: float = 0.0

@dataclass
class StationParams:
    P_cs_max: float
    price_buy: float
    price_sell: float
    n_ports: int = 4
    queue_len: int = 0
    n_serviceable: int = 0

def charging_departure_ready(energy: float, target: float) -> bool:
    """Use the exact operational target for admission and station release."""
    return float(energy) >= float(target)

class DEBStationScheduler:
    """
    Strict DEB scheduler for one lower-layer step.

    This implementation assigns each active vehicle the minimum charging power
    needed to satisfy the next-step strict DEB lower bound. The strict lower
    bound is a viability condition:

        E_next >= E_tar - eta_c * P_eff * remaining_time_after_next_step.

    Therefore, if the one-step constraints are feasible and satisfied at each
    lower step, the vehicle can still reach E_tar by its scheduled T_dep; at or
    after T_dep, the lower bound becomes E_tar.

    Physical constraints enforced here:
      - FCFS serviceable set is inherited from the environment queue snapshot.
      - P_eff is a conservative station-sharing power used only for DEB bounds.
      - per-vehicle charging power limit Pc <= P_c_max.
      - aggregate station power limit sum(Pc) <= P_cs_max.
      - proactive residual power may be used, but never beyond E_tar.
    """

    def __init__(self, dt_seconds: int=20, kappa_smooth: float=0.0, *, ports: int=4, max_active: int | None=None, deficit_weight_mult: float=0.0, min_active: int=1, extra_buffer_kappa: float=0.2, deb_power_chi: float=0.8, proactive_to_target: bool=True):
        self.dt = int(dt_seconds)
        self.ports = int(ports)
        self.max_active = max_active
        self.kappa = float(kappa_smooth)
        self.deficit_weight_mult = float(deficit_weight_mult)
        self.min_active = int(min_active)
        self.extra_buffer_kappa = float(min(1.0, max(0.0, extra_buffer_kappa)))
        self.deb_power_chi = float(max(0.0, deb_power_chi))
        self.proactive_to_target = bool(proactive_to_target)
        self.last_allocation_report: Dict[str, float | int] = {}

    def _active_prefix(self, vehicles: List[Dict], station: StationParams) -> List[Dict]:
        n = len(vehicles)
        if n == 0:
            return []
        serviceable_cap = int(getattr(station, 'n_serviceable', 0) or 0)
        port_cap = int(getattr(station, 'n_ports', self.ports) or self.ports)
        if self.max_active is not None:
            m = int(max(0, min(n, self.max_active, port_cap)))
        else:
            m = int(max(0, min(n, port_cap)))
        if serviceable_cap > 0:
            m = int(min(m, serviceable_cap))
        return vehicles[:m]

    @staticmethod
    def _vehicle_pmax(v: Dict, batt: BatteryParams) -> float:
        p = float(getattr(batt, 'P_c_max', 0.0))
        if p <= 1e-09:
            p = float(v.get('P_c_max', 0.0) or 0.0)
        return p

    def _station_port_count(self, station: StationParams) -> int:
        return max(1, int(getattr(station, 'n_ports', self.ports) or self.ports or 1))

    def _vehicle_peff(self, v: Dict, batt: BatteryParams, station: StationParams) -> float:
        """Conservative station-sharing power used only for DEB lower bounds."""
        p_max = max(1e-09, self._vehicle_pmax(v, batt))
        q_f = self._station_port_count(station)
        station_share = float(self.deb_power_chi) * float(station.P_cs_max) / float(q_f)
        return float(max(1e-09, min(p_max, station_share)))

    def strict_deb_bounds(self, E_now: float, t_now: float, T_dep: float, E_tar: float, batt: BatteryParams, E_min: float | None=None, P_eff: float | None=None) -> Tuple[float, float]:
        """
        Return the required next-step energy corridor [E_low, E_high].

        The lower bound is the strict departure-viability lower bound. The upper
        bound prevents unnecessary overcharging above E_tar while respecting the
        battery maximum SOC.
        """
        B = float(batt.B)
        eta_c = float(batt.eta_c)
        P_boundary = max(1e-09, float(batt.P_c_max if P_eff is None else P_eff))
        t_next = float(t_now) + float(self.dt)
        remaining_h_after_next = max(0.0, (float(T_dep) - t_next) / 3600.0)
        safety_min = float(batt.s_min) * B if E_min is None else float(E_min)
        E_low = float(E_tar) - eta_c * P_boundary * remaining_h_after_next
        E_low = max(safety_min, E_low)
        if t_next >= float(T_dep) - 1e-09:
            E_low = max(E_low, float(E_tar))
        E_low = min(max(E_low, 0.0), B)
        E_high = min(float(batt.s_max) * B, max(float(E_tar), E_low, float(E_now)))
        E_high = min(max(E_high, E_low), B)
        return (float(E_low), float(E_high))

    def deb_bounds(self, E_now: float, t: float, T_dep: float, E_tar: float, batt: BatteryParams) -> Tuple[float, float]:
        return self.strict_deb_bounds(E_now, t, T_dep, E_tar, batt, None)

    def _power_bounds_for_vehicle(self, v: Dict, station: StationParams) -> Tuple[float, float]:
        E = float(v['E'])
        T_dep = float(v['T_dep'])
        E_tar = float(v['E_tar'])
        t_now = float(v['t_now'])
        batt: BatteryParams = v['batt']
        B = float(batt.B)
        eta_c = float(batt.eta_c)
        P_c_max = self._vehicle_pmax(v, batt)
        batt.P_c_max = P_c_max
        P_eff = self._vehicle_peff(v, batt, station)
        E_min = float(v.get('E_min', float(batt.s_min) * B))
        hours = self.dt / 3600.0
        denom = max(1e-09, eta_c * hours)
        (E_low, E_high) = self.strict_deb_bounds(E, t_now, T_dep, E_tar, batt, E_min, P_eff)
        p_low = max(0.0, (float(E_low) - E) / denom)
        p_high = min(P_c_max, max(0.0, (float(E_high) - E) / denom))
        return (float(p_low), float(p_high))

    def check_feasible_once(self, vehicles: List[Dict], station: StationParams) -> bool:
        """Check strict one-step DEB feasibility for currently serviceable vehicles.

        This is kept for compatibility with older code. For admission screening,
        prefer ``check_continuation_feasible`` because it also checks queued
        vehicles that will not receive power in the next lower-layer step.
        """
        active = self._active_prefix(vehicles, station)
        if not active:
            return len(vehicles) == 0
        lows: List[float] = []
        for v in active:
            (p_low, p_high) = self._power_bounds_for_vehicle(v, station)
            if p_low > p_high + 1e-07:
                return False
            lows.append(float(p_low))
        return float(sum(lows)) <= float(station.P_cs_max) + 1e-07

    def check_continuation_feasible(self, vehicles: List[Dict], station: StationParams) -> bool:
        """Check one-step continuation feasibility of a station state.

        Vehicles occupying a FCFS charging port must have a feasible charging
        power satisfying their next-step strict DEB lower bound. Queued vehicles
        without a port receive zero power during this lower step; therefore their
        current energy must already satisfy the next-step DEB lower bound. This
        also checks cumulative station energy demand by deadline, which prevents
        admitting a set of individually feasible vehicles whose shared station
        transformer cannot charge them all by their T_dep deadlines.
        """
        vehicles = [v for v in vehicles if not charging_departure_ready(v['E'], v['E_tar'])]
        station = copy.copy(station)
        station.queue_len = len(vehicles)
        station.n_serviceable = min(len(vehicles), self._station_port_count(station))
        self.last_feasibility_report = {'port_available_flag': bool(int(getattr(station, 'n_serviceable', 0) or 0) > 0 or len(vehicles) == 0), 'single_vehicle_feasible_flag': True, 'cumulative_deadline_feasible_flag': True, 'next_step_power_feasible_flag': True, 'admission_accepted_flag': False, 'rejection_reason': ''}
        if not vehicles:
            self.last_feasibility_report['admission_accepted_flag'] = True
            return True
        active = self._active_prefix(vehicles, station)
        active_ids = {int(v['id']) for v in active}
        lows: List[float] = []
        deadline_rows: List[Tuple[float, float]] = []
        peff_rows: List[float] = []
        current_time = min((float(v.get('t_now', 0.0)) for v in vehicles))
        for v in vehicles:
            vid = int(v['id'])
            batt: BatteryParams = v['batt']
            batt.P_c_max = self._vehicle_pmax(v, batt)
            eta_c = max(1e-09, float(batt.eta_c))
            p_max = max(1e-09, float(batt.P_c_max))
            p_eff = self._vehicle_peff(v, batt, station)
            peff_rows.append(float(p_eff))
            t_now = float(v['t_now'])
            T_dep = float(v['T_dep'])
            E_now = float(v['E'])
            E_tar = float(v['E_tar'])
            required_energy = max(0.0, E_tar - E_now)
            max_possible_energy = eta_c * p_eff * max(0.0, T_dep - t_now) / 3600.0
            if required_energy > max_possible_energy + 1e-07:
                self.last_feasibility_report.update({'single_vehicle_feasible_flag': False, 'admission_accepted_flag': False, 'rejection_reason': 'single_vehicle_peff_deadline_infeasible', 'P_eff_i': float(p_eff), 'P_max_i': float(p_max), 'deb_power_chi': float(self.deb_power_chi), 'station_num_ports': int(self._station_port_count(station))})
                return False
            deadline_rows.append((T_dep, required_energy))
            if vid in active_ids:
                (p_low, p_high) = self._power_bounds_for_vehicle(v, station)
                if p_low > p_high + 1e-07:
                    self.last_feasibility_report.update({'next_step_power_feasible_flag': False, 'admission_accepted_flag': False, 'rejection_reason': 'vehicle_next_step_power_infeasible', 'P_eff_i': float(p_eff), 'P_max_i': float(p_max), 'deb_power_chi': float(self.deb_power_chi), 'station_num_ports': int(self._station_port_count(station))})
                    return False
                lows.append(float(p_low))
            else:
                E_min = float(v.get('E_min', float(batt.s_min) * float(batt.B)))
                (E_low, _) = self.strict_deb_bounds(E_now=E_now, t_now=t_now, T_dep=T_dep, E_tar=E_tar, batt=batt, E_min=E_min, P_eff=p_eff)
                if E_now + 1e-07 < float(E_low):
                    self.last_feasibility_report.update({'next_step_power_feasible_flag': False, 'admission_accepted_flag': False, 'rejection_reason': 'queued_vehicle_next_step_infeasible_without_port', 'P_eff_i': float(p_eff), 'P_max_i': float(p_max), 'deb_power_chi': float(self.deb_power_chi), 'station_num_ports': int(self._station_port_count(station))})
                    return False
        for h in sorted({float(t) for (t, _) in deadline_rows}):
            cumulative_required = sum((float(req) for (t, req) in deadline_rows if float(t) <= h + 1e-09))
            eta_station = min((max(1e-09, float(v['batt'].eta_c)) for v in vehicles))
            cumulative_available = float(station.P_cs_max) * max(0.0, h - float(current_time)) * eta_station / 3600.0
            if cumulative_required > cumulative_available + 1e-07:
                self.last_feasibility_report.update({'cumulative_deadline_feasible_flag': False, 'admission_accepted_flag': False, 'rejection_reason': 'station_cumulative_deadline_infeasible', 'deb_power_chi': float(self.deb_power_chi), 'station_num_ports': int(self._station_port_count(station)), 'P_eff_min': float(min(peff_rows)) if peff_rows else 0.0, 'P_eff_max': float(max(peff_rows)) if peff_rows else 0.0})
                return False
        ok = float(sum(lows)) <= float(station.P_cs_max) + 1e-07
        self.last_feasibility_report.update({'next_step_power_feasible_flag': bool(ok), 'admission_accepted_flag': bool(ok), 'rejection_reason': '' if ok else 'station_next_step_power_infeasible', 'deb_power_chi': float(self.deb_power_chi), 'station_num_ports': int(self._station_port_count(station)), 'P_eff_min': float(min(peff_rows)) if peff_rows else 0.0, 'P_eff_max': float(max(peff_rows)) if peff_rows else 0.0})
        return bool(ok)

    def check_horizon_feasible(self, vehicles: List[Dict], station: StationParams, trace_out: Dict | None=None) -> bool:
        """Verify the committed FCFS queue through its last departure deadline.

        The dry run uses ``solve_once`` at every charging sub-step and never
        mutates the observed station state. Future, unannounced requests are not
        included; each such request must pass a fresh admission test.
        """
        if trace_out is not None:
            trace_out.clear()
            trace_out.update({'initial': [{**{key: copy.deepcopy(value) for (key, value) in v.items() if key != 'batt'}, 'batt': asdict(v['batt'])} for v in vehicles], 'station': asdict(station), 'dt_seconds': self.dt, 'deb_power_chi': self.deb_power_chi, 'steps': [], 'capture_kind': 'formal_admission_dry_run'})
        queue = [v for v in copy.deepcopy(vehicles) if not charging_departure_ready(v['E'], v['E_tar'])]
        if not queue:
            self.last_feasibility_report = {'admission_accepted_flag': True, 'horizon_feasible_flag': True, 'horizon_steps': 0, 'rejection_reason': ''}
            return True
        dt = float(self.dt)
        if dt <= 0 or not math.isfinite(dt):
            raise ValueError('Charging-control step must be positive and finite')
        t_now = min((float(v['t_now']) for v in queue))
        last_deadline = max((float(v['T_dep']) for v in queue))
        if not math.isfinite(t_now) or not math.isfinite(last_deadline):
            raise ValueError('Admission deadlines must be finite')
        max_steps = max(1, int(math.ceil(max(0.0, last_deadline - t_now) / dt)) + 1)
        initial_station = copy.copy(station)
        initial_station.queue_len = len(queue)
        initial_station.n_serviceable = min(len(queue), self._station_port_count(station))
        if not self.check_continuation_feasible(queue, initial_station):
            self.last_feasibility_report.update({'horizon_feasible_flag': False, 'horizon_steps': 0})
            return False
        for step in range(max_steps):
            for v in queue:
                if t_now >= float(v['T_dep']) - 1e-07 and (not charging_departure_ready(v['E'], v['E_tar'])):
                    self.last_feasibility_report = {'admission_accepted_flag': False, 'horizon_feasible_flag': False, 'horizon_steps': step, 'rejection_reason': 'departure_energy_deficit'}
                    return False
                v['t_now'] = t_now
            station_step = copy.copy(station)
            station_step.queue_len = len(queue)
            station_step.n_serviceable = min(len(queue), self._station_port_count(station))
            for v in queue[station_step.n_serviceable:]:
                batt = v['batt']
                (low_next, _) = self.strict_deb_bounds(float(v['E']), t_now, float(v['T_dep']), float(v['E_tar']), batt, float(v.get('E_min', batt.s_min * batt.B)), self._vehicle_peff(v, batt, station_step))
                if float(v['E']) < low_next - 1e-07:
                    self.last_feasibility_report = {'admission_accepted_flag': False, 'horizon_feasible_flag': False, 'horizon_steps': step, 'rejection_reason': 'queued_vehicle_next_step_infeasible_without_port'}
                    return False
            if trace_out is not None:
                trace_event = {'t_start': float(t_now), 'before': [{**{key: copy.deepcopy(value) for (key, value) in v.items() if key != 'batt'}, 'batt': asdict(v['batt'])} for v in queue], 'station': asdict(station_step)}
                trace_out['steps'].append(trace_event)
            try:
                plan = self.solve_once(queue, station_step)
            except RuntimeError as exc:
                self.last_feasibility_report = {'admission_accepted_flag': False, 'horizon_feasible_flag': False, 'horizon_steps': step, 'rejection_reason': 'allocation_infeasible', 'allocation_error': str(exc)}
                return False
            if trace_out is not None:
                trace_event['powers'] = {str(int(vid)): float(control[0]) for (vid, control) in plan.items()}
            for v in queue:
                power = float(plan[int(v['id'])][0])
                v['E'] = min(float(v['E_tar']), float(v['E']) + float(v['batt'].eta_c) * power * dt / 3600.0)
            t_next = t_now + dt
            for v in queue:
                if t_next >= float(v['T_dep']) - 1e-07 and (not charging_departure_ready(v['E'], v['E_tar'])):
                    self.last_feasibility_report = {'admission_accepted_flag': False, 'horizon_feasible_flag': False, 'horizon_steps': step + 1, 'rejection_reason': 'departure_energy_deficit'}
                    return False
            queue = [v for v in queue if not charging_departure_ready(v['E'], v['E_tar'])]
            if not queue:
                self.last_feasibility_report = {'admission_accepted_flag': True, 'horizon_feasible_flag': True, 'horizon_steps': step + 1, 'rejection_reason': ''}
                return True
            t_now = t_next
        self.last_feasibility_report = {'admission_accepted_flag': False, 'horizon_feasible_flag': False, 'horizon_steps': max_steps, 'rejection_reason': 'deadline_horizon_exhausted'}
        return False

    def solve_once(self, vehicles: List[Dict], station: StationParams) -> Dict[int, Tuple[float, float]]:
        """Return one strict DEB charging plan for the current lower step.

        The plan first satisfies every serviceable vehicle's next-step DEB lower
        bound. When ``proactive_to_target`` is enabled, it then allocates
        residual transformer power toward E_tar by urgency, while capping every
        vehicle by its target energy. With ``proactive_to_target=False``, the
        legacy buffer-limited cap is retained for comparison. Unused transformer
        capacity is allowed; DEB is a feasibility controller, not a maximum
        charging-utilization controller.
        """
        out: Dict[int, Tuple[float, float]] = {int(v['id']): (0.0, 0.0) for v in vehicles}
        self.last_allocation_report = {'n_vehicles': int(len(vehicles)), 'n_active': 0, 'required_power_sum': 0.0, 'allocated_power_sum': 0.0, 'unused_power': float(max(0.0, station.P_cs_max)), 'extra_buffer_kappa': float(self.extra_buffer_kappa), 'proactive_to_target': bool(self.proactive_to_target)}
        if not vehicles:
            return out
        active = self._active_prefix(vehicles, station)
        if not active:
            return out
        lows: List[float] = []
        highs: List[float] = []
        p_to_targets: List[float] = []
        e_next_targets: List[Tuple[float, float, float, float]] = []
        meta: List[Tuple[float, float, float, int]] = []
        active_ids: List[int] = []
        peff_rows: List[float] = []
        self.last_allocation_report['n_active'] = int(len(active))
        for v in active:
            vid = int(v['id'])
            E_now = float(v['E'])
            T_dep = float(v['T_dep'])
            E_tar = float(v['E_tar'])
            t_now = float(v['t_now'])
            batt: BatteryParams = v['batt']
            batt.P_c_max = self._vehicle_pmax(v, batt)
            P_max = max(1e-09, float(batt.P_c_max))
            P_eff = self._vehicle_peff(v, batt, station)
            peff_rows.append(float(P_eff))
            eta_c = max(1e-09, float(batt.eta_c))
            denom = max(1e-09, eta_c * float(self.dt) / 3600.0)
            E_min = float(v.get('E_min', float(batt.s_min) * float(batt.B)))
            (E_min_next, _) = self.strict_deb_bounds(E_now=E_now, t_now=t_now, T_dep=T_dep, E_tar=E_tar, batt=batt, E_min=E_min, P_eff=P_eff)
            if charging_departure_ready(E_now, E_tar):
                p_low = 0.0
                p_high = 0.0
                p_to_target = 0.0
                gap = 0.0
                lows.append(0.0)
                highs.append(0.0)
                p_to_targets.append(0.0)
                e_next_targets.append((E_now, E_tar, eta_c, denom))
                meta.append((0.0, float(T_dep), 0.0, vid))
                active_ids.append(vid)
                continue
            p_low = max(0.0, (float(E_min_next) - E_now) / denom)
            if p_low > P_max + 1e-07:
                raise RuntimeError(f'DEB infeasible for vehicle {vid}: p_low={p_low:.6f}, P_max={P_max:.6f}, P_eff={P_eff:.6f}')
            p_to_target = max(0.0, (E_tar - E_now) / denom)
            if self.proactive_to_target:
                p_high = min(P_max, p_to_target)
            else:
                kappa = float(self.extra_buffer_kappa)
                E_buf_next = min(E_tar, float(E_min_next) + kappa * max(0.0, E_tar - float(E_min_next)))
                p_buf = max(0.0, (float(E_buf_next) - E_now) / denom)
                p_high = min(P_max, p_buf, p_to_target)
            p_high = max(float(p_low), float(p_high))
            lows.append(float(max(0.0, p_low)))
            highs.append(float(max(0.0, p_high)))
            p_to_targets.append(float(p_to_target))
            e_next_targets.append((E_now, E_tar, eta_c, denom))
            gap = max(0.0, E_tar - E_now)
            (E_min_now, _) = self.strict_deb_bounds(E_now=E_now, t_now=t_now - float(self.dt), T_dep=T_dep, E_tar=E_tar, batt=batt, E_min=E_min, P_eff=P_eff)
            slack = max(0.0, E_now - float(E_min_now))
            urgency = gap / max(float(self.dt), T_dep - t_now)
            meta.append((-float(urgency), float(T_dep), -float(gap), vid))
            active_ids.append(vid)
        total_low = float(sum(lows))
        cap = float(station.P_cs_max)
        self.last_allocation_report['required_power_sum'] = float(total_low)
        if total_low > cap + 1e-07:
            raise RuntimeError(f'DEB station infeasible: sum_p_low={total_low:.6f}, cap={cap:.6f}, n_active={len(active)}')
        alloc = [float(p) for p in lows]
        remaining = max(0.0, cap - float(sum(alloc)))
        priority = sorted(range(len(active_ids)), key=lambda k: meta[k])
        for k in priority:
            if remaining <= 1e-09:
                break
            if meta[k][0] >= -1e-12:
                continue
            extra_cap = max(0.0, float(highs[k]) - float(alloc[k]))
            extra = min(float(extra_cap), float(remaining))
            if extra <= 1e-09:
                continue
            alloc[k] += float(extra)
            remaining -= float(extra)
        for (vid, p, p_low, p_high, p_to_target, e_row) in zip(active_ids, alloc, lows, highs, p_to_targets, e_next_targets):
            if float(p) + 1e-07 < float(p_low):
                raise RuntimeError(f'DEB allocation lower-bound overwritten: vehicle={vid}, p_alloc={p:.6f}, p_req={p_low:.6f}')
            if float(p) > float(p_high) + 1e-07:
                raise RuntimeError(f'DEB allocation exceeds buffer/target cap: vehicle={vid}, p_alloc={p:.6f}, p_high={p_high:.6f}')
            if float(p) > float(p_to_target) + 1e-07:
                raise RuntimeError(f'DEB allocation would overcharge beyond E_tar: vehicle={vid}, p_alloc={p:.6f}, p_to_target={p_to_target:.6f}')
            (E_now_i, E_tar_i, eta_i, denom_i) = e_row
            E_next_i = float(E_now_i) + float(p) * float(denom_i)
            if float(E_now_i) <= float(E_tar_i) + 1e-07 and E_next_i > float(E_tar_i) + 1e-06:
                raise RuntimeError(f'DEB implied energy update exceeds E_tar: vehicle={vid}, E_next={E_next_i:.6f}, E_tar={float(E_tar_i):.6f}, eta={eta_i:.6f}')
        if float(sum(alloc)) > cap + 1e-07:
            raise RuntimeError(f'DEB allocation exceeds station capacity after final validation: sum_alloc={float(sum(alloc)):.6f}, cap={cap:.6f}')
        for (vid, p) in zip(active_ids, alloc):
            out[int(vid)] = (float(max(0.0, p)), 0.0)
        self.last_allocation_report['allocated_power_sum'] = float(sum(alloc))
        self.last_allocation_report['unused_power'] = float(max(0.0, cap - float(sum(alloc))))
        self.last_allocation_report['deb_power_chi'] = float(self.deb_power_chi)
        self.last_allocation_report['station_num_ports'] = int(self._station_port_count(station))
        self.last_allocation_report['P_eff_min'] = float(min(peff_rows)) if peff_rows else 0.0
        self.last_allocation_report['P_eff_max'] = float(max(peff_rows)) if peff_rows else 0.0
        return out

class RuleChargingScheduler:
    """
    Legacy rule scheduler kept for backward compatibility.

    The current no-DEB experiment path in env.py uses a fixed-power FCFS
    charging baseline instead of calling schedule_charging() every lower step.
    """

    def __init__(self, charge_power: float=200.0, soc_threshold: float=0.3, charge_to_target: bool=True):
        self.charge_power = float(charge_power)
        self.soc_threshold = float(soc_threshold)
        self.charge_to_target = bool(charge_to_target)

    def schedule_charging(self, vehicles):
        charging_plan = {}
        for v in vehicles:
            vid = int(v['id'])
            E = float(v['E'])
            batt = v['batt']
            B = float(batt.B)
            soc = E / max(1e-09, B)
            E_tar = float(v.get('E_tar', self.soc_threshold * B))
            p_raw = v.get('P_c_max', None)
            if p_raw is None or float(p_raw) <= 1e-09:
                P_c_max = self.charge_power
            else:
                P_c_max = float(p_raw)
            should_charge = soc < self.soc_threshold
            if self.charge_to_target:
                should_charge = should_charge or E < E_tar - 0.001
            Pc = min(self.charge_power, P_c_max) if should_charge else 0.0
            charging_plan[vid] = (float(Pc), 0.0)
        return charging_plan
