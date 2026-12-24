"""Fleet simulation, vehicle transitions and dispatch execution."""
from __future__ import annotations
import copy, math, random, heapq, time, json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from hcfs.environment.costs import ChargingWaitTracker
from collections import deque
from hcfs.safety.rcsc import SafetyShield, ShieldConfig, RCSC_OUTCOMES, PHYSICAL_ENERGY_FLOOR_KWH, rcsc_energy_margins
from hcfs.charging.scheduler import DEBStationScheduler, BatteryParams, StationParams, charging_departure_ready
import hcfs.charging.admission as admission
from hcfs.charging.certificates import construct_candidate, control_mismatch, first_step_plan, model_signature, stable_digest, state_mismatch, suffix_verdict

@dataclass
class GridConfig:
    n_x: int = 10
    n_y: int = 10
    spacing: float = 1.0
    speed_kmph: float = 45.0
    network_file: str = ''
    network_one_based: bool = True
    fft_unit: str = 'min'
    length_unit: str = 'mile'

@dataclass
class FleetConfig:
    N: int = 30
    B_kwh_range: Tuple[float, float] = (60.0, 60.0)
    soc0_range: Tuple[float, float] = (0.6, 0.8)
    E_min_soc: float = 0.1
    aux_kwh_per_h: float = 0.01
    kwh_per_km: float = 0.2
    true_kwh_per_km: Optional[float] = None
    energy_upper_multiplier: Optional[float] = None
    energy_quantile_level: float = 0.95
    energy_predictor_sigma: float = 0.01
    energy_noise_sigma: float = 0.01
    energy_noise_bias: float = 0.0
    energy_noise_clip: bool = True
    cost_per_km: float = 0.15
    reserve_soc: float = 0.05

@dataclass
class StationConfig:
    n_stations: int = 5
    ports_per_station: int = 3
    P_cs_ratio: float = 1.0
    P_cs_max: float = 150
    P_c_max: float = 60.0
    eta_c: float = 1.0
    price_buy: float = 0.15
    price_sell: float = 0.0
    target_soc: float = 0.8
    departure_slack_steps: int = 1
    t_dep_power_chi: float = 0.8
    t_dep_alpha: float = 1.2
    t_dep_buffer_steps: int = 2
    min_dwell_steps: int = 1
    deb_extra_buffer_kappa: float = 0.2
    deb_power_chi: float = 0.8
    no_deb_power_ratio: float = 0.8
    deb_proactive_to_target: bool = True
    station_placement: str = 'farthest'

@dataclass
class DemandConfig:
    lam_base: float = 0.05
    profile_24h: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    overdisp_k: float = 5.0
    hotspot_K: int = 5
    hotspot_radius_km: float = 2.5
    hotspot_prob: float = 0.2
    short_trip_mean_km: float = 3.0
    order_min_dist_km: float = 1.0
    order_max_dist_km: float = 6.0
    reward_per_km: float = 2
    deadline_slack_min: tuple = (6, 12)
    cancel_after_min: int = 10
    cancel_grace_min: int = 5
    pickup_wait_limit_sec: float | None = None

@dataclass
class TimeConfig:
    dt_upper_sec: int = 120
    dt_lower_sec: int = 30
    episode_minutes: int = 24 * 60
    seed: int = 123

@dataclass
class ActionSlots:
    K_orders: int = 5
    R_reloc: int = 1
    F_stations: int = 2

    @property
    def act_dim(self) -> int:
        return self.K_orders + self.R_reloc + self.F_stations + 1

@dataclass
class CostThresholds:
    d1_deplete: float = 0.1
    d2_sla: float = 0.1
    d3_cap: float = 0.05
    Lmax_sec: float = 300.0
    pickup_window_sec: float = 180.0
    press_occ_threshold: float = 0.8
    press_power_threshold: float = 0.8
    press_w_occ: float = 0.5
    press_w_power: float = 0.5

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)

def sincos_time_of_day(minute: int) -> Tuple[float, float]:
    theta = 2 * math.pi * (minute % 1440) / 1440.0
    return (math.sin(theta), math.cos(theta))

def softclip(x, lo, hi):
    return max(lo, min(hi, x))

class FleetEnvironment:
    r4c2_certified_optimizer = True
    adaptive_strategy_variant = 'evidence_guided'

    def __init__(self, grid=GridConfig(), fleet=FleetConfig(), stations=StationConfig(), demand=DemandConfig(), timecfg=TimeConfig(), slots=ActionSlots(), costs=CostThresholds()):
        self.gcfg = grid
        self.fcfg = fleet
        self.scfg = stations
        self.dcfg = demand
        self.tcfg = timecfg
        self.slots = slots
        self.costs = costs
        self.station_admission_enabled = True
        self.use_full_horizon_admission = True
        self.certificate_maintenance_enabled = True
        self.adaptive_deb_enabled = False
        self.rejected_waiting_enabled = False
        self.use_projected_recovery_admission = True
        self.require_rcsc_screening = False
        self.rcsc_post_task_reserve_soc = 0.0
        self.rcsc_direct_charge_reserve_soc = 0.0
        set_seed(self.tcfg.seed)
        self._demand_seed_base = int(self.tcfg.seed) + 1000000
        self._demand_call_idx = 0
        self._build_grid()
        self._place_stations()
        self._init_state()
        self._init_energy_accounting()
        self.pickup_flags = {veh_id: 0.0 for veh_id in self.get_agents()}
        self.e_sigma = float(self.fcfg.energy_noise_sigma)
        self.energy_calibration_sha256 = ''
        self.t_sigma = 0.1
        self.speed_mps = float(getattr(self, 'ff_speed_kmph', self.gcfg.speed_kmph)) * 1000 / 3600.0
        self.max_time = self.tcfg.episode_minutes * 60
        self.replan_km = 3.0
        self._last_obs: Dict[int, np.ndarray] = {}
        self._last_ctx: Dict[int, np.ndarray] = {}
        self.arrivaled_last = 0
        self.canceled_last = 0
        self.served_last = 0
        self.charged_last = 0
        self.delayed_last = 0
        self.delay_time = 0.0
        self.deplete_last = 0
        self.route_deplete_last = 0
        self.travel_task_last = 0
        self.travel_route_last = 0
        self.route_violation_last = 0
        self.route_unsafe_start_last = 0
        self.route_first_crossing_last = 0
        self.route_energy_completed_last = 0
        self.route_energy_exceed_last = 0
        self.composite_energy_completed_last = 0
        self.composite_energy_exceed_last = 0
        self.rcsc_accepted_route_last = 0
        self.rcsc_accepted_crossing_last = 0
        self.energy_segment_records_last = []
        self.route_energy_records_last = []
        self.composite_energy_records_last = []
        self.rcsc_decision_records_last = []
        self.rcsc_reroute_records_last = []
        self.record_energy_audit = False
        self.record_admission_diagnostics = False
        self.admission_diagnostic_context = {}
        self.admission_diagnostic_records_last = []
        self.physical_deplete_last = 0
        self.physical_deplete_total = 0
        self.energy_segment_count_last = 0
        self.energy_exceed_count_last = 0
        self.energy_excess_kwh_last = 0.0
        self.energy_max_relative_residual_last = 0.0
        self.energy_overdraw_count_last = 0
        self.energy_overdraw_kwh_last = 0.0
        self.depart_last = 0
        self.depart_ready_last = 0
        self.depart_deficit_last = 0.0
        self.depart_total = 0
        self.depart_ready_total = 0
        self.depart_deficit_total = 0.0
        self.dep_deadline_check_last = 0
        self.dep_ready_deadline_last = 0
        self.dep_deadline_deficit_last = 0.0
        self.dep_delay_sec_last = 0.0
        self.dep_deadline_check_total = 0
        self.dep_ready_deadline_total = 0
        self.dep_deadline_deficit_total = 0.0
        self.dep_delay_sec_total = 0.0
        self.admitted_charging_vehicle_last = 0
        self.admitted_charging_vehicle_total = 0
        self.admission_attempt_last = 0
        self.admission_attempt_total = 0
        self.admission_rejection_last = 0
        self.admission_rejection_total = 0
        self.admission_reroute_last = 0
        self.admission_reroute_total = 0
        self.admission_no_station_last = 0
        self.admission_no_station_total = 0
        self.deb_admitted_last = 0
        self.deb_admitted_total = 0
        self.deb_target_check_last = 0
        self.deb_target_check_total = 0
        self.deb_target_ready_last = 0
        self.deb_target_ready_total = 0
        self.target_departure_check_last = 0
        self.target_departure_check_total = 0
        self.on_time_departure_readiness_last = 0
        self.on_time_departure_readiness_total = 0
        self.departure_energy_deficit_at_t_dep_last = 0.0
        self.departure_energy_deficit_at_t_dep_total = 0.0
        self.soc_at_t_dep_sum_last = 0.0
        self.soc_at_t_dep_sum_total = 0.0
        self.soc_at_t_dep_count_last = 0
        self.soc_at_t_dep_count_total = 0
        self.charging_cost_last = 0.0
        self.charging_cost_total = 0.0
        self.departure_soc_sum_last = 0.0
        self.departure_soc_sum_total = 0.0
        self.departure_soc_count_last = 0
        self.departure_soc_count_total = 0
        self.over_target_energy_last = 0.0
        self.over_target_energy_total = 0.0
        self.debug_deb = bool(getattr(self, 'debug_deb', False))
        self.debug_t_dep = bool(getattr(self, 'debug_t_dep', False))
        self.deb_infeasible_last = 0
        self.deb_infeasible_total = 0
        self.deb_next_step_violation_last = 0
        self.deb_next_step_violation_total = 0
        self.deb_queued_boundary_violation_last = 0
        self.deb_queued_boundary_violation_total = 0
        self.departure_readiness_failure_last = 0
        self.departure_readiness_failure_total = 0
        self.departure_energy_deficit_last = 0.0
        self.departure_energy_deficit_total = 0.0
        self.deb_debug_events_last = 0
        self.deb_debug_events_total = 0
        self.deb_debug_records_last: List[Dict[str, Any]] = []
        self.t_dep_debug_events_last = 0
        self.t_dep_debug_events_total = 0
        self.t_dep_debug_records_last: List[Dict[str, Any]] = []
        self.DEB_iter_k = 1
        self._station_energy_acc_kwh = {sid: 0.0 for sid in self.station_data.keys()}
        self._last_aux_cost_info: Dict[str, float] = {}

    def obs_dim(self) -> int:
        return 35

    def global_ctx_dim(self) -> int:
        return 9

    def act_dim(self) -> int:
        return self.slots.act_dim

    def _init_energy_accounting(self):
        self._energy_E_ref = float(sum((v['E'] for v in self.veh.values()))) if hasattr(self, 'veh') else 0.0
        self._energy_acc = {'drive_kwh': 0.0, 'idle_kwh': 0.0, 'charge_batt_kwh': 0.0, 'discharge_batt_kwh': 0.0, 'grid_buy_kwh': 0.0, 'grid_sell_kwh': 0.0}

    def _zero_energy_acc(self):
        for k in self._energy_acc:
            self._energy_acc[k] = 0.0

    def pop_energy_stats(self) -> dict:
        """
        读取并清空“自上次 pop 以来”的能量统计。
        建议：每个 upper step 完整执行完（含 charging 子步）后调用一次。
        """
        E_now = float(sum((v['E'] for v in self.veh.values())))
        ref = float(getattr(self, '_energy_E_ref', E_now))
        drive = float(self._energy_acc['drive_kwh'])
        idle = float(self._energy_acc['idle_kwh'])
        chg = float(self._energy_acc['charge_batt_kwh'])
        dchg = float(self._energy_acc['discharge_batt_kwh'])
        deficit = drive + idle + dchg - chg
        expected_delta = -drive - idle - dchg + chg
        net_delta = E_now - ref
        balance_error = net_delta - expected_delta
        out = dict(self._energy_acc)
        out.update({'E_ref_kwh': ref, 'E_now_kwh': E_now, 'net_delta_batt_kwh': net_delta, 'deficit_batt_kwh': deficit, 'balance_error_kwh': balance_error, 'other_loss_kwh': float(max(0.0, -balance_error)), 'other_gain_kwh': float(max(0.0, balance_error))})
        self._zero_energy_acc()
        self._energy_E_ref = E_now
        return out

    def _build_grid(self):
        net_file = getattr(self.gcfg, 'network_file', '') or ''
        if net_file:
            self._build_road_network_from_file(net_file)
            self._compute_network_scale()
        else:
            self.nodes = []
            for iy in range(self.gcfg.n_y):
                for ix in range(self.gcfg.n_x):
                    self.nodes.append((ix * self.gcfg.spacing, iy * self.gcfg.spacing))
            self.n_nodes = len(self.nodes)
            self._sp_time_sec = None
            self._sp_dist_km = None
            self.ff_speed_kmph = float(self.gcfg.speed_kmph)
            self._network_scale_factor = self.gcfg.spacing * max(self.gcfg.n_x, self.gcfg.n_y)

    def _build_road_network_from_file(self, network_file: str):
        links = self._load_network_links(network_file, one_based=bool(getattr(self.gcfg, 'network_one_based', True)), fft_unit=str(getattr(self.gcfg, 'fft_unit', 'min')), length_unit=str(getattr(self.gcfg, 'length_unit', 'km')))
        max_node = 0
        for (u, v, _, _) in links:
            if u > max_node:
                max_node = u
            if v > max_node:
                max_node = v
        self.n_nodes = int(max_node) + 1
        self._adj = [[] for _ in range(self.n_nodes)]
        (total_len_km, total_time_h) = (0.0, 0.0)
        for (u, v, length_km, fft_sec) in links:
            u = int(u)
            v = int(v)
            fft_sec = float(fft_sec)
            length_km = float(length_km)
            if fft_sec <= 0 or length_km < 0:
                continue
            self._adj[u].append((v, length_km, fft_sec))
            total_len_km += length_km
            total_time_h += fft_sec / 3600.0
        self.ff_speed_kmph = total_len_km / max(1e-09, total_time_h)
        (self._sp_time_sec, self._sp_dist_km) = self._all_pairs_shortest_paths()
        coords = self._classical_mds(self._sp_dist_km.astype(np.float64), dim=2)
        coords = coords - coords.min(axis=0, keepdims=True)
        self.nodes = [(float(coords[i, 0]), float(coords[i, 1])) for i in range(self.n_nodes)]

    def _load_network_links(self, network_file: str, one_based: bool, fft_unit: str, length_unit: str):
        p = self._resolve_network_path(network_file)
        suf = p.suffix.lower()
        if suf in {'.tntp', '.net', '.txt'}:
            return self._load_tntp_links(p, one_based=one_based, fft_unit=fft_unit, length_unit=length_unit)
        return self._load_tntp_links(p, one_based=one_based, fft_unit=fft_unit, length_unit=length_unit)

    @staticmethod
    def _resolve_network_path(network_file: str) -> Path:
        p = Path(network_file)
        if p.is_absolute() and p.exists():
            return p
        if p.exists():
            return p.resolve()
        here = Path(__file__).resolve().parent
        p2 = (here / p).resolve()
        if p2.exists():
            return p2
        raise FileNotFoundError(f'network_file not found: {network_file} (tried CWD and {here})')

    @staticmethod
    def _convert_length_to_km(x: float, length_unit: str) -> float:
        u = (length_unit or 'km').lower()
        if u in {'km', 'kilometer', 'kilometers'}:
            return float(x)
        if u in {'m', 'meter', 'meters'}:
            return float(x) / 1000.0
        if u in {'mi', 'mile', 'miles'}:
            return float(x) * 1.609344
        if u in {'ft', 'feet', 'feets'}:
            return float(x) * 1.609344 / 5280.0
        return float(x)

    @staticmethod
    def _convert_time_to_sec(x: float, fft_unit: str) -> float:
        u = (fft_unit or 'min').lower()
        if u in {'sec', 's', 'second', 'seconds'}:
            return float(x)
        if u in {'hour', 'h', 'hr', 'hours'}:
            return float(x) * 3600.0
        return float(x) * 60.0

    def _load_tntp_links(self, path: Path, one_based: bool, fft_unit: str, length_unit: str):
        links = []
        for raw in path.read_text(encoding='utf-8', errors='ignore').splitlines():
            line = raw.strip()
            if not line or line.startswith('~'):
                continue
            if line.startswith('<'):
                continue
            if 'END OF FILE' in line.upper():
                break
            if line.endswith(';'):
                line = line[:-1].strip()
            parts = line.replace('\t', ' ').split()
            if len(parts) < 4:
                continue
            try:
                u = int(float(parts[0]))
                v = int(float(parts[1]))
            except Exception:
                continue
            try:
                if len(parts) >= 5:
                    length_val = float(parts[3])
                    fft_val = float(parts[4])
                else:
                    length_val = float(parts[2])
                    fft_val = float(parts[3])
            except Exception:
                continue
            if one_based:
                u -= 1
                v -= 1
            if fft_val == 0:
                fft_val = 1e-06
            length_km = self._convert_length_to_km(length_val, length_unit)
            fft_sec = self._convert_time_to_sec(fft_val, fft_unit)
            links.append((u, v, length_km, fft_sec))
        if not links:
            raise ValueError(f'No links parsed from {path}. Check format/units.')
        return links

    def _all_pairs_shortest_paths(self):
        n = int(self.n_nodes)
        sp_time = np.full((n, n), np.inf, dtype=np.float32)
        sp_dist = np.full((n, n), np.inf, dtype=np.float32)
        eps = 1e-09
        for s in range(n):
            best_t = [float('inf')] * n
            best_d = [float('inf')] * n
            best_t[s] = 0.0
            best_d[s] = 0.0
            pq = [(0.0, 0.0, s)]
            while pq:
                (t, d, u) = heapq.heappop(pq)
                if t > best_t[u] + eps:
                    continue
                if abs(t - best_t[u]) <= eps and d > best_d[u] + eps:
                    continue
                for (v, l_km, tt_sec) in self._adj[u]:
                    nt = t + float(tt_sec)
                    nd = d + float(l_km)
                    if nt < best_t[v] - eps or (abs(nt - best_t[v]) <= eps and nd < best_d[v] - eps):
                        best_t[v] = nt
                        best_d[v] = nd
                        heapq.heappush(pq, (nt, nd, v))
            sp_time[s, :] = np.array(best_t, dtype=np.float32)
            sp_dist[s, :] = np.array(best_d, dtype=np.float32)
        finite_d = sp_dist[np.isfinite(sp_dist)]
        finite_t = sp_time[np.isfinite(sp_time)]
        max_d = float(finite_d.max()) if finite_d.size else 1.0
        max_t = float(finite_t.max()) if finite_t.size else 1.0
        sp_dist[~np.isfinite(sp_dist)] = max_d * 10.0
        sp_time[~np.isfinite(sp_time)] = max_t * 10.0
        return (sp_time, sp_dist)

    @staticmethod
    def _classical_mds(D: np.ndarray, dim: int=2) -> np.ndarray:
        n = D.shape[0]
        D2 = D ** 2
        J = np.eye(n) - np.ones((n, n)) / float(n)
        B = -0.5 * J @ D2 @ J
        (vals, vecs) = np.linalg.eigh(B)
        idx = np.argsort(vals)[::-1]
        vals = np.maximum(vals[idx][:dim], 0.0)
        vecs = vecs[:, idx][:, :dim]
        return vecs * np.sqrt(vals)

    def _euclidean_node_dist(self, i: int, j: int) -> float:
        (xi, yi) = self.nodes[int(i)]
        (xj, yj) = self.nodes[int(j)]
        return math.hypot(xi - xj, yi - yj)

    def _place_stations(self):
        method = getattr(self.scfg, 'station_placement', 'farthest')
        if method == 'random':
            idxs = np.random.choice(self.n_nodes, size=self.scfg.n_stations, replace=False)
            self.stations_idx = list(map(int, idxs))
        elif method == 'farthest':
            first = int(np.random.randint(0, self.n_nodes))
            selected = [first]
            while len(selected) < self.scfg.n_stations:
                best_node = None
                best_dist = -1.0
                for node in range(self.n_nodes):
                    if node in selected:
                        continue
                    if getattr(self, '_sp_dist_km', None) is not None:
                        dmin = min((float(self._sp_dist_km[int(node), int(s)]) for s in selected))
                    else:
                        dmin = min((self._euclidean_node_dist(int(node), int(s)) for s in selected))
                    if dmin > best_dist:
                        best_dist = dmin
                        best_node = node
                selected.append(int(best_node))
            self.stations_idx = selected
        else:
            raise ValueError(f'Unknown station placement method: {method}')
        self.station_data = {}
        for (sid, nidx) in enumerate(self.stations_idx):
            self.station_data[sid] = {'node': int(nidx), 'queue': [], 'P_cs_max': self.scfg.P_cs_ratio * self.scfg.P_cs_max, 'price_buy': self.scfg.price_buy}

    def _initial_vehicles(self):
        vehicles: Dict[int, Dict] = {}
        for i in range(self.fcfg.N):
            B = np.random.uniform(*self.fcfg.B_kwh_range)
            soc0 = np.random.uniform(*self.fcfg.soc0_range)
            node = int(np.random.randint(0, self.n_nodes))
            vehicles[i] = {'id': i, 'B': B, 'E': soc0 * B, 'node': node, 'mode': 'idle', 'target': None, 'job': None, 'deadline': None, 'E_min': self.fcfg.E_min_soc * B, 'move_dst_node': None, 'move_remain_km': 0.0, 'move_remain_sec': 0.0, 'E_tar': None, 'T_dep': None, 'T_dep_sched': None, 'P_c_max': self.scfg.P_c_max, 'fixed_charge_power': None, 'last_charge_power': 0.0, 'last_pickup_response_sec': None, 'dep_deadline_checked': False, 'deb_control_deadline_checked': False, 'target_departure_checked': False, 'deb_admitted_session': False, 'route_audit': None, 'pending_recovery_audit': None, 'waiting_for_admission': None, 'locked': False}
        return vehicles

    def _init_state(self):
        self.t_sec = 0
        self._charging_certificates = {}
        admission.initialize(self)
        self.rejected_vehicle_events = []
        self.rejected_vehicle_events_last = []
        self._certificate_version = 0
        self.certificate_counts = {}
        self.certificate_events = []
        self.admission_diagnostic_records_last = []
        self.certificate_guarantee_state = {int(sid): {'status': 'EMPTY', 'reason': 'no_committed_vehicle', 't_sec': 0.0} for sid in self.station_data}
        self._certificate_plan_source = {}
        self.certificate_online_time_sec = 0.0
        self._route_audit_sequence = 0
        self._demand_call_idx = 0
        for sid in self.station_data:
            self.station_data[sid]['queue'].clear()
        self.veh = self._initial_vehicles()
        self.order_id = 0
        self.avg_order_length = 0.0
        self._station_energy_acc_kwh = {sid: 0.0 for sid in self.station_data.keys()}
        self._ep_order_dist_sum_km = 0.0
        self._ep_order_count = 0
        self._ep_completed_order_dist_sum_km = 0.0
        self._ep_completed_order_count = 0
        self._ep_canceled_order_dist_sum_km = 0.0
        self._ep_canceled_order_count = 0
        self._last_order_dist_sum_km = 0.0
        self._last_order_count = 0
        self._last_completed_order_dist_sum_km = 0.0
        self._last_completed_order_count = 0
        self._last_canceled_order_dist_sum_km = 0.0
        self._last_canceled_order_count = 0
        self.arrivaled_last = 0
        self.canceled_last = 0
        self.pickup_response_last = 0.0
        self.pickup_response_count_last = 0
        self.pickup_response_total = 0.0
        self.pickup_response_count_total = 0
        self.pending: List[Dict] = []
        self.active: Dict[int, Dict] = {}
        self._generate_orders(self.tcfg.dt_upper_sec)
        self.done_flag = False
        self.lead_hist = deque(maxlen=5000)
        self.wait_hist = deque(maxlen=5000)
        self.inveh_hist = deque(maxlen=5000)
        self.depart_last = 0
        self.depart_ready_last = 0
        self.depart_deficit_last = 0.0
        self.depart_total = 0
        self.depart_ready_total = 0
        self.depart_deficit_total = 0.0
        self.dep_deadline_check_last = 0
        self.dep_ready_deadline_last = 0
        self.dep_deadline_deficit_last = 0.0
        self.dep_delay_sec_last = 0.0
        self.dep_deadline_check_total = 0
        self.dep_ready_deadline_total = 0
        self.dep_deadline_deficit_total = 0.0
        self.dep_delay_sec_total = 0.0
        self.admitted_charging_vehicle_last = 0
        self.admitted_charging_vehicle_total = 0
        self.admission_attempt_last = 0
        self.admission_attempt_total = 0
        self.admission_rejection_last = 0
        self.admission_rejection_total = 0
        self.admission_reroute_last = 0
        self.admission_reroute_total = 0
        self.admission_no_station_last = 0
        self.admission_no_station_total = 0
        self.deb_admitted_last = 0
        self.deb_admitted_total = 0
        self.deb_target_check_last = 0
        self.deb_target_check_total = 0
        self.deb_target_ready_last = 0
        self.deb_target_ready_total = 0
        self.target_departure_check_last = 0
        self.target_departure_check_total = 0
        self.on_time_departure_readiness_last = 0
        self.on_time_departure_readiness_total = 0
        self.departure_energy_deficit_at_t_dep_last = 0.0
        self.departure_energy_deficit_at_t_dep_total = 0.0
        self.soc_at_t_dep_sum_last = 0.0
        self.soc_at_t_dep_sum_total = 0.0
        self.soc_at_t_dep_count_last = 0
        self.soc_at_t_dep_count_total = 0
        self.charging_cost_last = 0.0
        self.charging_cost_total = 0.0
        self.departure_soc_sum_last = 0.0
        self.departure_soc_sum_total = 0.0
        self.departure_soc_count_last = 0
        self.departure_soc_count_total = 0
        self.over_target_energy_last = 0.0
        self.over_target_energy_total = 0.0
        self.deb_infeasible_last = 0
        self.deb_infeasible_total = 0
        self.deb_next_step_violation_last = 0
        self.deb_next_step_violation_total = 0
        self.deb_queued_boundary_violation_last = 0
        self.deb_queued_boundary_violation_total = 0
        self.departure_readiness_failure_last = 0
        self.departure_readiness_failure_total = 0
        self.departure_energy_deficit_last = 0.0
        self.departure_energy_deficit_total = 0.0
        self.deb_debug_events_last = 0
        self.deb_debug_events_total = 0
        self.deb_debug_records_last = []
        self.t_dep_debug_events_last = 0
        self.t_dep_debug_events_total = 0
        self.t_dep_debug_records_last = []
        self.physical_deplete_last = 0
        self.physical_deplete_total = 0

    def _dedupe_queues(self):
        for (sid, sd) in self.station_data.items():
            if not sd['queue']:
                continue
            seen = set()
            uniq = []
            for vid in sd['queue']:
                if vid not in seen:
                    seen.add(vid)
                    uniq.append(vid)
            sd['queue'] = uniq

    def reset(self):
        self._init_state()
        self._init_energy_accounting()

    def get_agents(self) -> List[int]:
        return list(self.veh.keys())

    def _norm_dist(self, d_km: float) -> float:
        if not hasattr(self, '_network_scale_factor'):
            self._compute_network_scale()
        return float(d_km / max(1e-09, float(self._network_scale_factor)))

    def _norm_time(self, t_sec: float) -> float:
        return float(min(1.0, max(0.0, float(t_sec) / max(1.0, float(self.max_time)))))

    def _candidate_feature_blocks(self, vid: int, k_orders: int=3, k_stations: int=3) -> np.ndarray:
        """
        Candidate-aware local state approximation:
          - top-k nearby orders: pickup distance / conservative pickup time / conservative pickup energy / remaining slack
          - top-k nearby stations: distance / conservative travel time / conservative energy / queue ratio
        This is still compact, but much closer to the paper's candidate-aware state than pure aggregate stats.
        """
        v = self.veh[vid]
        node = int(v['node'])
        feats: List[float] = []
        nearby_orders = sorted(self.pending, key=lambda o: self._dist_nodes(node, o['pickup_node']))[:k_orders]
        for o in nearby_orders:
            dist = self._dist_nodes(node, o['pickup_node'])
            t_q = self.predict_time_quantile({'type': 'move', 'src': node, 'dst': o['pickup_node']})
            e_q = self.predict_energy_quantile({'type': 'move', 'src': node, 'dst': o['pickup_node']})
            slack = max(0.0, float(o.get('pickup_deadline', self.t_sec)) - float(self.t_sec))
            feats.extend([self._norm_dist(dist), self._norm_time(t_q), float(min(1.0, e_q / max(1e-09, float(v['B'])))), self._norm_time(slack)])
        while len(feats) < 4 * k_orders:
            feats.extend([0.0, 0.0, 0.0, 0.0])
        st_sorted = sorted(range(len(self.stations_idx)), key=lambda sid: self._dist_nodes(node, self.station_data[sid]['node']))[:k_stations]
        for sid in st_sorted:
            st_node = int(self.station_data[sid]['node'])
            dist = self._dist_nodes(node, st_node)
            t_q = self.predict_time_quantile({'type': 'move', 'src': node, 'dst': st_node})
            e_q = self.predict_energy_quantile({'type': 'move', 'src': node, 'dst': st_node})
            q_ratio = len(self.station_data[sid]['queue']) / max(1.0, float(self.scfg.ports_per_station))
            feats.extend([self._norm_dist(dist), self._norm_time(t_q), float(min(1.0, e_q / max(1e-09, float(v['B'])))), float(min(1.0, q_ratio))])
        while len(feats) < 4 * k_orders + 4 * k_stations:
            feats.extend([0.0, 0.0, 0.0, 0.0])
        return np.asarray(feats, dtype=np.float32)

    def obs_and_ctx(self, vid: int):
        v = self.veh[vid]
        E_over_B = v['E'] / v['B']
        (x, y) = self.nodes[v['node']]
        (nearest_d, nearest_sid) = self._nearest_station_dist(v['node'])
        if hasattr(self, '_network_scale_factor'):
            x_n = x / self._network_scale_factor
            y_n = y / self._network_scale_factor
            nearest_d_n = nearest_d / self._network_scale_factor
        else:
            self._compute_network_scale()
            x_n = x / self._network_scale_factor
            y_n = y / self._network_scale_factor
            nearest_d_n = nearest_d / self._network_scale_factor
        n_orders = len(self.pending)
        n_orders_n = min(1.0, n_orders / (self.fcfg.N * 0.2 + 1e-09))
        free_port_ratio = self._free_port_ratio()
        avg_queue = self._avg_queue()
        (demand_mean, demand_var) = self._demand_stats()
        (tod_s, tod_c) = sincos_time_of_day(self.t_sec // 60)
        obs_base = np.array([E_over_B, x_n, y_n, free_port_ratio, nearest_d_n, n_orders_n, tod_s, tod_c, avg_queue, demand_mean, demand_var], dtype=np.float32)
        cand_feats = self._candidate_feature_blocks(vid)
        obs = np.concatenate([obs_base, cand_feats], axis=0).astype(np.float32)
        gctx = np.array([self._mean_free_cap(), self._var_free_cap(), avg_queue, self._var_queue(), tod_s, tod_c, demand_mean, demand_var, float(self.scfg.price_buy)], dtype=np.float32)
        self._last_obs[vid] = obs
        self._last_ctx[vid] = gctx
        veh_state = {'E': v['E'], 'B': v['B'], 'E_min': v['E_min'], 'node': v['node'], 'mode': v['mode'], 'move_remain_km': v['move_remain_km'], 'at_station': v['mode'] == 'at_station', 'deadline': v.get('deadline', None), 'locked': v['locked']}
        return (obs, veh_state, gctx)

    def _compute_network_scale(self):
        """计算TNTP网络的尺度因子，用于坐标标准化"""
        if not hasattr(self, 'nodes') or not self.nodes:
            self._network_scale_factor = 1.0
            return
        xs = [node[0] for node in self.nodes]
        ys = [node[1] for node in self.nodes]
        max_x = max(xs) if xs else 1.0
        min_x = min(xs) if xs else 0.0
        max_y = max(ys) if ys else 1.0
        min_y = min(ys) if ys else 0.0
        width = max_x - min_x
        height = max_y - min_y
        if width <= 0 or height <= 0:
            self._network_scale_factor = 1.0
        else:
            self._network_scale_factor = max(width, height)
        if self._network_scale_factor <= 1e-09:
            self._network_scale_factor = 1.0

    def get_obs(self, vid: int):
        return self.obs_and_ctx(vid)

    def get_obs_last(self, vid: int):
        return (self._last_obs.get(vid, self.obs_and_ctx(vid)[0]), {'E': self.veh[vid]['E'], 'node': self.veh[vid]['node'], 'mode': self.veh[vid]['mode'], 'move_remain_km': self.veh[vid]['move_remain_km'], 'at_station': self.veh[vid]['mode'] == 'at_station'}, self._last_ctx.get(vid, np.zeros(self.global_ctx_dim(), np.float32)))

    def build_shield(self) -> SafetyShield:
        """
        使用车辆状态和配置参数来构建 SafetyShield
        """

        def e_quantile(state, action) -> float:
            return self.predict_energy_quantile(action)

        def t_quantile(state, action) -> float:
            return self.predict_time_quantile(action)

        def nearest_station(node_j, veh_state, action, action_energy):
            node_j = int(node_j)
            if not self.station_admission_enabled:
                return self.nearest_station(node_j)
            if not self.use_projected_recovery_admission:
                return self.nearest_serviceable_station(node_j, None)
            vid = int(veh_state['id'])
            start = int(veh_state['node'])
            typ = action.get('type')
            if typ == 'order':
                pickup = int(action['pickup_node'])
                travel_time = self.predict_time_quantile({'type': 'move', 'src': start, 'dst': pickup})
                travel_time += self.predict_time_quantile({'type': 'move', 'src': pickup, 'dst': node_j})
            else:
                travel_time = self.predict_time_quantile({'type': 'move', 'src': start, 'dst': node_j})
            for sid in sorted(self.station_data, key=lambda s: self._dist_nodes(node_j, self.station_data[s]['node'])):
                station_node = int(self.station_data[sid]['node'])
                recovery = self.predict_energy_quantile({'type': 'charge', 'src': node_j, 'target': sid})
                residual = self.route_residual_margin(start, node_j)
                residual += self.route_residual_margin(node_j, station_node)
                arrival_energy = float(veh_state['E']) - float(action_energy) - float(recovery) - float(residual)
                if arrival_energy < float(veh_state['E_min']) - 1e-07:
                    continue
                arrival_time = float(self.t_sec) + float(travel_time)
                arrival_time += self.predict_time_quantile({'type': 'charge', 'src': node_j, 'target': sid})
                arrival_time = math.ceil(arrival_time / self.tcfg.dt_upper_sec) * self.tcfg.dt_upper_sec
                if self.station_admission_feasible(vid, int(sid), t_arr=arrival_time, E_arr=arrival_energy):
                    return int(sid)
            return None

        def cap_risk(state, action) -> float:
            return self.arrival_capacity_risk(action) if self.station_admission_enabled else 0.0

        def order_time_risk(state, action) -> float:
            if action.get('type') != 'order':
                return 0.0
            oid = action.get('order_id', None)
            order = None
            for o in self.pending:
                if o.get('id') == oid:
                    order = o
                    break
            if order is None:
                return 1.0
            if int(state['node']) == int(order['pickup_node']):
                earliest_pickup = float(self.t_sec) + self.tcfg.dt_upper_sec
                return 0.0 if earliest_pickup <= self._effective_pickup_deadline(order) else 1.0
            if self.dcfg.pickup_wait_limit_sec is not None:
                return 0.0 if self._pickup_window_feasible(state['node'], order) else 1.0
            t_need = self.predict_time_quantile({'type': 'move', 'src': state['node'], 'dst': order['pickup_node']})
            slack = float(order.get('pickup_deadline', self.t_sec)) - float(self.t_sec)
            if slack <= 1e-09:
                return 1.0
            return max(0.0, (t_need - slack) / max(1e-09, slack)) if t_need > slack else 0.0

        def emergency_charge_candidates(state):
            candidates = []
            for sid in sorted(self.station_data):
                if not self._emergency_station_hardware_available(sid):
                    continue
                action = {'type': 'charge', 'target': int(sid), 'rank': 0}
                predicted = self.predict_energy_quantile({'type': 'charge', 'src': int(state['node']), 'target': int(sid)})
                if not math.isfinite(predicted) or float(state['E']) - predicted < PHYSICAL_ENERGY_FLOOR_KWH:
                    continue
                action['_emergency_projected_admission'] = self.station_admission_feasible(int(state['id']), int(sid)) if self.station_admission_enabled else True
                candidates.append(action)
            return candidates
        return SafetyShield(ShieldConfig(risk_threshold=0.05, time_risk_threshold=0.05, L_min=self.fcfg.E_min_soc * 100.0, q=float(self.fcfg.energy_quantile_level), extra_post_task_margin_soc=self.rcsc_post_task_reserve_soc, extra_to_station_margin_soc=self.rcsc_direct_charge_reserve_soc), e_quantile, nearest_station, cap_risk, time_quantile_fn=t_quantile, order_time_risk_fn=order_time_risk, emergency_charge_candidates_fn=emergency_charge_candidates)

    def _emergency_station_hardware_available(self, sid: int) -> bool:
        station = self.station_data.get(int(sid))
        return bool(station is not None and int(self.scfg.ports_per_station) > 0 and (float(station.get('P_cs_max', 0.0)) > 0.0) and (float(self.scfg.P_c_max) > 0.0) and (float(self.scfg.eta_c) > 0.0))

    def _resolve_order_for_action(self, action: Dict) -> Optional[Dict]:
        """Return the order referenced by an action, if it is still known."""
        oid = action.get('order_id', None)
        if oid is None:
            return None
        oid = int(oid)
        for o in self.pending:
            if int(o.get('id', -1)) == oid:
                return o
        if oid in self.active:
            return self.active[oid]
        return None

    def route_residual_margin(self, src: int, dst: int) -> float:
        """Additional absolute margin; the relative allowance is in the predictor.

        A calibrated quantile is not a deterministic bound. Exceedances are
        measured separately during evaluation.
        """
        return 0.0

    def _energy_noise_draw(self, vid, event=None):
        return float(np.random.normal(0.0, self.e_sigma))

    def _sample_energy_noise_multiplier(self, vid=None, event=None) -> float:
        """Sample realized energy independently of the prediction allowance."""
        eps = self._energy_noise_draw(vid, event)
        if self.fcfg.energy_noise_clip:
            z = self._z_of_quantile(float(self.fcfg.energy_quantile_level))
            limit = z * float(self.fcfg.energy_predictor_sigma)
            eps = float(np.clip(eps, -limit, limit))
        return max(0.0, 1.0 + float(self.fcfg.energy_noise_bias) + eps)

    def nearest_serviceable_station(self, node: int, vid: Optional[int]=None) -> Optional[int]:
        """Nearest station that currently passes the admission screen.

        If ``vid`` is None, use a light non-overload check. When a vehicle id is
        provided, use the full DEB admission feasibility screen. With admission
        disabled, retain only the geometric station choice.
        """
        candidates = sorted(range(len(self.stations_idx)), key=lambda sid: self._dist_nodes(int(node), self.station_data[int(sid)]['node']))
        for sid in candidates:
            sid = int(sid)
            if not self.station_admission_enabled:
                return sid
            if vid is None:
                max_queue = int(max(1, int(self.scfg.ports_per_station)) * 4)
                if len(self.station_data[sid].get('queue', [])) < max_queue:
                    return sid
            elif self.station_admission_feasible(int(vid), sid):
                return sid
        return None

    def action_safety_margin(self, veh_state: Dict, action: Dict) -> float:
        """Compute the paper-style action safety margin sigma_i(t).

        For order-serving, the checked route is current -> pickup -> dropoff,
        followed by recovery from the dropoff node to the nearest serviceable
        charging station. For relocation, the checked route is current -> target
        -> nearest serviceable charging station. For charge actions, the checked
        route is current -> selected station.
        """
        E = float(veh_state.get('E', 0.0))
        E_min = float(veh_state.get('E_min', 0.0))
        node = int(veh_state.get('node', 0))
        typ = action.get('type', 'idle')
        if typ in ('idle', 'noop'):
            return E - E_min
        if typ == 'order':
            order = self._resolve_order_for_action(action)
            pickup = action.get('pickup_node', None)
            drop = action.get('drop_node', None)
            if pickup is None and order is not None:
                pickup = order.get('pickup_node')
            if drop is None and order is not None:
                drop = order.get('drop_node')
            if pickup is None or drop is None:
                return -1000000000.0
            pickup = int(pickup)
            drop = int(drop)
            e_route = self.predict_energy_quantile({'type': 'move', 'src': node, 'dst': pickup})
            e_route += self.predict_energy_quantile({'type': 'move', 'src': pickup, 'dst': drop})
            terminal = drop
        elif typ == 'reloc':
            target = action.get('target', None)
            if target is None:
                return E - E_min
            terminal = int(target)
            e_route = self.predict_energy_quantile({'type': 'move', 'src': node, 'dst': terminal})
        elif typ == 'charge':
            sid = action.get('target', None)
            if isinstance(sid, tuple):
                sid = sid[1]
            if sid is None or int(sid) not in self.station_data:
                return -1000000000.0
            e_route = self.predict_energy_quantile({'type': 'charge', 'src': node, 'target': int(sid)})
            return E - E_min - float(e_route) - self.route_residual_margin(node, self.station_data[int(sid)]['node'])
        else:
            return E - E_min
        rec_sid = self.nearest_serviceable_station(terminal, None)
        if rec_sid is None:
            return -1000000000.0
        rec_node = int(self.station_data[int(rec_sid)]['node'])
        e_recovery = self.predict_energy_quantile({'type': 'charge', 'src': terminal, 'target': int(rec_sid)})
        residual = self.route_residual_margin(node, terminal) + self.route_residual_margin(terminal, rec_node)
        return E - E_min - float(e_route) - float(e_recovery) - float(residual)

    def action_safety_cost(self, vid: int, action: Dict) -> float:
        """Legacy safety-margin diagnostic; not used by the new C1 cost."""
        v = self.veh[int(vid)]
        sigma = self.action_safety_margin(v, action)
        sigma_bar = float(getattr(self.costs, 'sigma_bar_kwh', self.fcfg.reserve_soc * float(v['B'])))
        return float(max(0.0, (sigma_bar - sigma) / sigma_bar))

    def estimate_nominal_T_dep(self, sid: int, queue_pos: int, t0: float) -> float:
        """Nominal station-service deadline used for diagnostics.

        This is not used to force infeasible DEB contracts. The actual DEB
        control horizon is assigned by the workload-aware FCFS schedule below.
        If the workload-aware departure exceeds this nominal time, the delay is
        still measured against this nominal schedule through ``T_dep_sched``.
        """
        ports = max(1, int(self.scfg.ports_per_station))
        queue_pos = max(0, int(queue_pos))
        batches_ahead = queue_pos // ports
        nominal_session_sec = float(getattr(self.scfg, 'nominal_session_sec', 40.0 * 60.0))
        queue_wait_sec = float(batches_ahead * getattr(self.scfg, 'queue_wave_sec', 10.0 * 60.0))
        return float(t0) + queue_wait_sec + nominal_session_sec

    def _effective_contract_power(self, sid: int) -> float:
        """Conservative per-vehicle charging power used for DEB contract timing."""
        sid = int(sid)
        ports = max(1, int(self.scfg.ports_per_station))
        station_cap = float(self.station_data.get(sid, {}).get('P_cs_max', self.scfg.P_cs_max))
        chi = float(getattr(self.scfg, 't_dep_power_chi', 0.8))
        per_port_share = max(0.0, chi) * station_cap / float(ports)
        return max(1e-09, min(float(self.scfg.P_c_max), float(per_port_share)))

    def _required_charge_seconds(self, sid: int, E_now: float, E_tar: float) -> float:
        """Minimum time needed to reach E_tar under the contract power."""
        need = max(0.0, float(E_tar) - float(E_now))
        if need <= 1e-09:
            return 0.0
        P_eff = self._effective_contract_power(int(sid))
        eta = max(1e-09, float(self.scfg.eta_c))
        return 3600.0 * need / max(1e-09, eta * P_eff)

    def _align_to_lower_step_grid(self, t: float) -> float:
        dt = max(1e-09, float(self.tcfg.dt_lower_sec))
        return float(math.ceil(float(t) / dt - 1e-12) * dt)

    def _t_dep_debug_enabled(self) -> bool:
        return bool(getattr(self, 'debug_t_dep', False))

    def _log_t_dep_debug(self, fields: Dict[str, Any]) -> None:
        if not self._t_dep_debug_enabled():
            return
        record = dict(fields)
        self.t_dep_debug_events_last = int(getattr(self, 't_dep_debug_events_last', 0)) + 1
        self.t_dep_debug_events_total = int(getattr(self, 't_dep_debug_events_total', 0)) + 1
        if len(getattr(self, 't_dep_debug_records_last', [])) < 200:
            self.t_dep_debug_records_last.append(record)
        print('[T_DEP DEBUG]', record)

    def _generate_t_dep_for_entry(self, sid: int, *, vid: int, E_arr: float, E_tar: float, T_arr: float, service_start: float) -> Tuple[float, Dict[str, float]]:
        """Generate an aligned, physically feasible charging target time.

        Energies are kWh, powers are kW, and times are seconds. The charging
        session uses the same generated T_dep for DEB and no-DEB; only DEB uses
        it for continuation-feasible admission and dynamic boundaries.
        """
        sid = int(sid)
        dt_sec = max(1e-09, float(self.tcfg.dt_lower_sec))
        ports = max(1, int(self.scfg.ports_per_station))
        station_cap = float(self.station_data.get(sid, {}).get('P_cs_max', self.scfg.P_cs_max))
        vehicle_pmax = float(self.scfg.P_c_max)
        if int(vid) in self.veh:
            vehicle_pmax = float(self.veh[int(vid)].get('P_c_max', vehicle_pmax) or vehicle_pmax)
        eta_c = max(1e-09, float(self.scfg.eta_c))
        chi = float(getattr(self.scfg, 't_dep_power_chi', 0.8))
        alpha = float(getattr(self.scfg, 't_dep_alpha', 1.2))
        buffer_steps = int(getattr(self.scfg, 't_dep_buffer_steps', 2))
        min_dwell_steps = max(1, int(getattr(self.scfg, 'min_dwell_steps', 1)))
        P_eff = min(vehicle_pmax, max(0.0, chi) * station_cap / float(ports))
        P_eff = max(1e-06, float(P_eff))
        delta_E = max(0.0, float(E_tar) - float(E_arr))
        T_buffer_sec = max(0.0, float(buffer_steps) * dt_sec)
        if delta_E <= 1e-06:
            T_chg_min_sec = 0.0
            T_dep_raw = float(T_arr) + float(min_dwell_steps) * dt_sec
        else:
            T_chg_min_sec = delta_E / max(1e-06, eta_c * P_eff) * 3600.0
            T_dep_raw = float(service_start) + max(1.0, alpha) * T_chg_min_sec + T_buffer_sec
        T_dep_aligned = self._align_to_lower_step_grid(T_dep_raw)
        if T_dep_aligned <= float(T_arr) + 1e-09:
            T_dep_aligned = self._align_to_lower_step_grid(float(T_arr) + dt_sec)
        required_energy = delta_E
        max_possible_energy = eta_c * max(1e-09, vehicle_pmax) * max(0.0, T_dep_aligned - float(T_arr)) / 3600.0
        physical_feasible = bool(required_energy <= max_possible_energy + 1e-06)
        if not physical_feasible:
            min_feasible_raw = float(T_arr) + required_energy / max(1e-06, eta_c * max(1e-09, vehicle_pmax)) * 3600.0 + dt_sec
            T_dep_aligned = self._align_to_lower_step_grid(min_feasible_raw)
            max_possible_energy = eta_c * max(1e-09, vehicle_pmax) * max(0.0, T_dep_aligned - float(T_arr)) / 3600.0
            physical_feasible = bool(required_energy <= max_possible_energy + 1e-06)
        debug = {'vehicle_id': int(vid), 'station_id': int(sid), 'T_arr': float(T_arr), 'service_start': float(service_start), 'T_dep_raw': float(T_dep_raw), 'T_dep_aligned': float(T_dep_aligned), 'E_arr': float(E_arr), 'E_current': float(E_arr), 'E_tar': float(E_tar), 'delta_E': float(delta_E), 'eta_c': float(eta_c), 'vehicle_max_charging_power': float(vehicle_pmax), 'station_transformer_capacity': float(station_cap), 'station_num_ports': float(ports), 'P_eff': float(P_eff), 'chi': float(chi), 'alpha': float(alpha), 'T_chg_min_sec': float(T_chg_min_sec), 'T_buffer_sec': float(T_buffer_sec), 'delta_t_sec': float(dt_sec), 'physical_feasible_flag': bool(physical_feasible), 'max_possible_energy': float(max_possible_energy), 'required_energy': float(required_energy), 'departure_energy_deficit': 0.0, 'departure_delay': 0.0}
        self._log_t_dep_debug(debug)
        return (float(T_dep_aligned), debug)

    def _queue_contract_schedule(self, sid: int, entries: List[Dict], t_now: float) -> Dict[int, float]:
        """Workload-aware FCFS departure horizons for a station queue.

        The old implementation used a fixed nominal session time. With lower
        charging power or fewer ports, that can admit a vehicle whose DEB lower
        bound later requires more than ``P_c_max``. This helper assigns the DEB
        horizon from an explicit FCFS workload calculation. Each entry is placed
        on the earliest available port, receives a conservative generated
        departure target based on required energy and effective charging power,
        and that target is aligned to the lower charging-control grid.
        """
        ports = max(1, int(self.scfg.ports_per_station))
        t0 = float(t_now)
        port_ready = [t0 for _ in range(ports)]
        out: Dict[int, float] = {}
        for item in entries:
            vid = int(item['id'])
            j = int(np.argmin(port_ready))
            T_arr = float(item.get('T_arr', item.get('station_enter_t', t0)))
            service_start = max(T_arr, float(port_ready[j]))
            (finish, _) = self._generate_t_dep_for_entry(int(sid), vid=vid, E_arr=float(item['E']), E_tar=float(item['E_tar']), T_arr=T_arr, service_start=service_start)
            out[vid] = float(finish)
            port_ready[j] = float(finish)
        return out

    def _station_queue_entries_for_contract(self, sid: int, *, candidate: Optional[Dict]=None, t_now: Optional[float]=None) -> List[Dict]:
        """Build ordered queue entries used by the FCFS contract scheduler."""
        sid = int(sid)
        entries: List[Dict] = []
        for vid in list(self.station_data[sid].get('queue', [])):
            if int(vid) not in self.veh:
                continue
            v = self.veh[int(vid)]
            B = float(v['B'])
            E_now = float(v['E'])
            E_tar = v.get('E_tar', None)
            if E_tar is None:
                E_tar = min(B, max(E_now, float(self.scfg.target_soc) * B))
            entries.append({'id': int(vid), 'E': E_now, 'E_tar': float(E_tar), 'B': B, 'T_arr': float(v.get('station_enter_t', t_now if t_now is not None else self.t_sec) or self.t_sec)})
        if candidate is not None:
            entries.append({'id': int(candidate['id']), 'E': float(candidate['E']), 'E_tar': float(candidate['E_tar']), 'B': float(candidate.get('B', self.veh[int(candidate['id'])]['B'])), 'T_arr': float(candidate.get('T_arr', candidate.get('t_now', t_now if t_now is not None else self.t_sec)))})
        return entries

    def _station_charge_binding(self, v: Dict, *, arrival_override: Optional[float]=None) -> Dict:
        """Freeze this charging session's actual arrival energy, separately from E_min."""
        op_min = float(v['E_min'])
        if not self.adaptive_deb_enabled:
            return {'E_min': op_min}
        stored = v.get('charge_arrival_energy')
        if arrival_override is None and stored is None:
            raise AssertionError('adaptive charging session lacks fixed arrival energy')
        arrival = float(stored if arrival_override is None else arrival_override)
        if not math.isfinite(arrival) or arrival < 0 or arrival > float(v['B']):
            raise AssertionError('invalid charging-session arrival energy')
        return {'E_min': min(op_min, arrival), 'E_min_op': op_min, 'E_arr': arrival, 'charge_mode': 'RECOVERY' if 0 < arrival < op_min else 'NORMAL'}

    def tentative_station_request(self, vid: int, sid: int, *, t_arr: Optional[float]=None, E_arr: Optional[float]=None) -> Dict:
        """Build a tentative charging request for DEB admission screening."""
        vid = int(vid)
        sid = int(sid)
        v = self.veh[vid]
        node = int(v['node'])
        if t_arr is None or E_arr is None:
            e_to_station = self.predict_energy_quantile({'type': 'charge', 'src': node, 'target': sid})
            t_to_station = self.predict_time_quantile({'type': 'charge', 'src': node, 'target': sid})
            E_arr = max(0.0, float(v['E']) - float(e_to_station)) if E_arr is None else float(E_arr)
            if t_arr is None:
                predicted_arrival = float(self.t_sec) + float(t_to_station)
                t_arr = math.ceil(predicted_arrival / self.tcfg.dt_upper_sec) * self.tcfg.dt_upper_sec
            else:
                t_arr = float(t_arr)
        else:
            E_arr = float(E_arr)
            t_arr = float(t_arr)
        B = float(v['B'])
        E_tar = min(B, max(E_arr, float(self.scfg.target_soc) * B))
        queue_pos = len(self.station_data[sid].get('queue', []))
        t0 = float(t_arr)
        T_dep_sched = self.estimate_nominal_T_dep(sid, queue_pos, t0)
        candidate_core = {'id': vid, 'E': float(E_arr), 'E_tar': float(E_tar), 'B': B, 'T_arr': float(t0)}
        entries = self._station_queue_entries_for_contract(sid, candidate=candidate_core, t_now=t0)
        T_dep = self._queue_contract_schedule(sid, entries, t0).get(vid, T_dep_sched)
        result = {'id': vid, 'queue_pos': int(queue_pos), 'is_serviceable': bool(queue_pos < int(self.scfg.ports_per_station)), 'E': float(E_arr), 'E_min': float(v['E_min']), 'T_dep': float(T_dep), 'T_dep_sched': float(T_dep_sched), 'E_tar': float(E_tar), 'T_arr': float(t0), 'batt': {'B': float(B), 's_min': float(self.fcfg.E_min_soc), 's_max': 0.9, 'eta_c': float(self.scfg.eta_c), 'P_c_max': float(self.scfg.P_c_max)}, 't_now': t0, 'P_c_max': float(self.scfg.P_c_max)}
        result.update(self._station_charge_binding(v, arrival_override=float(E_arr)))
        return result

    def station_snapshot_with_candidate(self, vid: int, sid: int, *, t_arr: Optional[float]=None, E_arr: Optional[float]=None) -> Dict:
        """Return a station snapshot after tentatively inserting one vehicle."""
        sid = int(sid)
        candidate = self.tentative_station_request(int(vid), sid, t_arr=t_arr, E_arr=E_arr)
        snap = self.station_snapshot(t_now_override=float(candidate.get('T_arr', self.t_sec)))[sid]
        vehicles = list(snap['vehicles'])
        existing_ids = {int(v['id']) for v in vehicles}
        if int(vid) not in existing_ids:
            vehicles.append(candidate)
        station_params = dict(snap['station_params'])
        station_params['queue_len'] = int(len(vehicles))
        station_params['n_serviceable'] = int(min(int(self.scfg.ports_per_station), len(vehicles)))
        return {'vehicles': vehicles, 'station_params': station_params}

    def station_admission_feasible(self, vid: int, sid: int, *, t_arr: Optional[float]=None, E_arr: Optional[float]=None, trace_out: Optional[Dict[str, Any]]=None) -> bool:
        """DEB-based charging admission screening.

        A station is admissible only if the post-admission station snapshot
        admits a full committed-queue continuation under the same FCFS and DEB
        allocation used during execution. Unannounced future arrivals are
        handled by a new admission check when they occur.
        """
        sid = int(sid)
        vid = int(vid)
        if sid not in self.station_data or vid not in self.veh:
            if trace_out is not None:
                trace_out.update({'status': 'FAIL', 'reason': 'unknown_vehicle_or_station'})
            return False
        try:
            pack = self.station_snapshot_with_candidate(vid, sid, t_arr=t_arr, E_arr=E_arr)
            candidate_for_screen = next((item for item in pack['vehicles'] if int(item['id']) == vid), None)
            if self.adaptive_deb_enabled and candidate_for_screen is not None and (float(candidate_for_screen['E']) <= 0.0) and (float(candidate_for_screen['E_min_op']) > 0.0):
                if trace_out is not None:
                    trace_out.update({'status': 'FAIL', 'reason': 'physical_zero_recovery_unsupported'})
                return False
            if trace_out is not None:
                candidate = next((item for item in pack['vehicles'] if int(item['id']) == vid), None)
                trace_out['screen_queue_ids'] = [int(item['id']) for item in pack['vehicles']]
                if candidate is not None:
                    trace_out.update({'candidate_target_kwh': float(candidate['E_tar']), 'candidate_deadline_sec': float(candidate['T_dep']), 'candidate_queue_pos': int(candidate['queue_pos'])})
            vehicles = []
            for item in pack['vehicles']:
                batt = BatteryParams(**item['batt'])
                vehicles.append({'id': int(item['id']), 'E': float(item['E']), 'E_min': float(item.get('E_min', 0.0)), 'T_dep': float(item['T_dep']), 'E_tar': float(item['E_tar']), 'batt': batt, 't_now': float(item.get('t_now', self.t_sec)), 'P_c_max': float(self.scfg.P_c_max)})
                if self.adaptive_deb_enabled:
                    vehicles[-1].update({'E_min_op': float(item['E_min_op']), 'E_arr': float(item['E_arr']), 'charge_mode': item['charge_mode']})
            port_available_flag = int(pack['station_params'].get('n_serviceable', 0)) > 0
            scheduler = DEBStationScheduler(dt_seconds=int(self.tcfg.dt_lower_sec), ports=int(self.scfg.ports_per_station), max_active=int(self.scfg.ports_per_station), extra_buffer_kappa=float(getattr(self.scfg, 'deb_extra_buffer_kappa', 0.2)), deb_power_chi=float(getattr(self.scfg, 'deb_power_chi', 0.8)), proactive_to_target=bool(getattr(self.scfg, 'deb_proactive_to_target', True)))
            station_params = StationParams(**pack['station_params'])
            if self.use_full_horizon_admission:
                accepted = bool(scheduler.check_horizon_feasible(vehicles, station_params))
            else:
                accepted = bool(scheduler.check_continuation_feasible(vehicles, station_params))
            report = dict(getattr(scheduler, 'last_feasibility_report', {}) or {})
            if trace_out is not None:
                trace_out.update({'status': 'PASS' if accepted else 'FAIL', 'reason': str(report.get('rejection_reason', '')) if not accepted else '', 'report': report})
            if self._deb_debug_enabled():
                candidate_peff = self._deb_effective_power(self.veh[int(vid)], station_id=sid)
                self._log_deb_debug('admission_screen', {'tentative_admission_vehicle_id': int(vid), 'station_id': int(sid), 'current_time': float(t_arr if t_arr is not None else self.t_sec), 'P_eff_i': float(candidate_peff.get('P_eff', 0.0)), 'P_eff_min': float(report.get('P_eff_min', report.get('P_eff_i', 0.0))), 'P_eff_max': float(report.get('P_eff_max', report.get('P_eff_i', 0.0))), 'deb_power_chi': float(report.get('deb_power_chi', getattr(self.scfg, 'deb_power_chi', 0.8))), 'station_num_ports': int(report.get('station_num_ports', self.scfg.ports_per_station)), 'port_available_flag': bool(report.get('port_available_flag', port_available_flag)), 'single_vehicle_feasible_flag': bool(report.get('single_vehicle_feasible_flag', accepted)), 'cumulative_deadline_feasible_flag': bool(report.get('cumulative_deadline_feasible_flag', accepted)), 'next_step_power_feasible_flag': bool(report.get('next_step_power_feasible_flag', accepted)), 'horizon_feasible_flag': bool(report.get('horizon_feasible_flag', accepted)), 'horizon_steps': int(report.get('horizon_steps', 0)), 'admission_accepted_flag': bool(accepted), 'rejection_reason': str(report.get('rejection_reason', '' if accepted else 'continuation_feasibility_failed')), 'queue_len': int(pack['station_params'].get('queue_len', 0))})
            return accepted
        except Exception as exc:
            if trace_out is not None:
                trace_out.update({'status': 'ERROR', 'reason': repr(exc)})
            if self._deb_debug_enabled():
                self._log_deb_debug('admission_screen', {'tentative_admission_vehicle_id': int(vid), 'station_id': int(sid), 'current_time': float(t_arr if t_arr is not None else self.t_sec), 'P_eff_i': 0.0, 'P_eff_min': 0.0, 'P_eff_max': 0.0, 'deb_power_chi': float(getattr(self.scfg, 'deb_power_chi', 0.8)), 'station_num_ports': int(self.scfg.ports_per_station), 'port_available_flag': False, 'single_vehicle_feasible_flag': False, 'cumulative_deadline_feasible_flag': False, 'next_step_power_feasible_flag': False, 'admission_accepted_flag': False, 'rejection_reason': 'exception'})
            return False

    def _certificate_event(self, kind: str, sid: int, t_now: float, reason: str='') -> None:
        self.certificate_counts[kind] = self.certificate_counts.get(kind, 0) + 1
        state_by_event = {'committed': 'CERTIFIED', 'reconstructed': 'CERTIFIED', 'deb_matched': 'CERTIFIED', 'certificate_backup': 'CERTIFIED', 'shifted': 'CERTIFIED', 'completed': 'EMPTY', 'invalidated': 'RECOVERY', 'unprotected': 'UNCERTIFIED', 'post_execution_invalidated': 'UNCERTIFIED', 'execution_failed': 'UNCERTIFIED'}
        if kind in state_by_event:
            self.certificate_guarantee_state[int(sid)] = {'status': state_by_event[kind], 'reason': str(reason or kind), 't_sec': float(t_now)}
        if kind not in ('committed', 'shifted', 'deb_matched', 'completed'):
            self.certificate_events.append({'event': kind, 'station_id': int(sid), 't_sec': float(t_now), 'reason': str(reason), 'guarantee_state': self.certificate_guarantee_state[int(sid)]['status'], 'unfinished_vehicle_ids': [int(vid) for vid in self.station_data[int(sid)]['queue'] if int(vid) in self.veh and self.veh[int(vid)].get('E_tar') is not None and (float(self.veh[int(vid)]['E']) < float(self.veh[int(vid)]['E_tar']))]})

    def _record_certificate_execution(self, sid: int, t_start: float, requested: dict, executed: dict, source: str) -> None:
        if source == 'deb_matched' and self.certificate_guarantee_state[int(sid)]['status'] == 'CERTIFIED':
            return
        t_next = float(t_start) + float(self.tcfg.dt_lower_sec)
        P_cap = float(self.station_data[int(sid)]['P_cs_max'])
        powers = {int(vid): float(values[0]) for (vid, values) in executed.items()}
        physical_ok = all((math.isfinite(p) and 0.0 <= p <= float(self.scfg.P_c_max) for p in powers.values())) and sum(powers.values()) <= P_cap and (sum((p > 0.0 for p in powers.values())) <= int(self.scfg.ports_per_station))
        deficits = {str(vid): float(self.veh[int(vid)]['E_tar'] - self.veh[int(vid)]['E']) for vid in self.station_data[int(sid)]['queue'] if int(vid) in self.veh and self.veh[int(vid)].get('E_tar') is not None and (self.veh[int(vid)].get('T_dep') is not None) and (float(self.veh[int(vid)]['T_dep']) <= t_next) and (float(self.veh[int(vid)]['E']) < float(self.veh[int(vid)]['E_tar']))}
        self.certificate_events.append({'event': 'execution_audit', 'station_id': int(sid), 't_sec': float(t_start), 'control_source': source, 'requested_control': {str(k): [float(x) for x in v] for (k, v) in requested.items()}, 'executed_control': {str(k): [float(x) for x in v] for (k, v) in executed.items()}, 'post_guarantee_state': self.certificate_guarantee_state[int(sid)]['status'], 'unfinished_vehicle_ids': [int(vid) for vid in self.station_data[int(sid)]['queue'] if int(vid) in self.veh and self.veh[int(vid)].get('E_tar') is not None and (float(self.veh[int(vid)]['E']) < float(self.veh[int(vid)]['E_tar']))], 'physical_constraints_ok': bool(physical_ok), 'deadline_deficits_kwh': deficits})

    def _arrival_certificate(self, vid: int, sid: int, t_arr: float, energy: float) -> tuple[dict, dict | None]:
        started = time.perf_counter()
        if admission.enabled(self):
            try:
                return admission.prepare_arrival(self, int(vid), int(sid), float(t_arr), float(energy))
            finally:
                self.certificate_online_time_sec += time.perf_counter() - started
        try:
            pack = self.station_snapshot_with_candidate(int(vid), int(sid), t_arr=float(t_arr), E_arr=float(energy))
            vehicles = []
            for row in pack['vehicles']:
                vehicles.append({'id': int(row['id']), 'E': float(row['E']), 'E_min': float(row['E_min']), 'E_tar': float(row['E_tar']), 'T_dep': float(row['T_dep']), 't_now': float(row['t_now']), 'batt': BatteryParams(**row['batt']), 'P_c_max': float(self.scfg.P_c_max)})
                if self.adaptive_deb_enabled:
                    vehicles[-1].update({'E_min_op': float(row['E_min_op']), 'E_arr': float(row['E_arr']), 'charge_mode': row['charge_mode']})
            scheduler = DEBStationScheduler(dt_seconds=int(self.tcfg.dt_lower_sec), ports=int(self.scfg.ports_per_station), max_active=int(self.scfg.ports_per_station), extra_buffer_kappa=float(getattr(self.scfg, 'deb_extra_buffer_kappa', 0.2)), deb_power_chi=float(getattr(self.scfg, 'deb_power_chi', 0.8)), proactive_to_target=bool(getattr(self.scfg, 'deb_proactive_to_target', True)))
            return construct_candidate(scheduler, vehicles, StationParams(**pack['station_params']), int(sid), model_signature(self, int(sid)))
        finally:
            self.certificate_online_time_sec += time.perf_counter() - started

    def _commit_arrival_certificate(self, vid: int, sid: int, t_now: float, cert: dict, deb_flag: bool) -> bool:
        if admission.enabled(self, deb_flag):
            return admission.commit(self, int(vid), int(sid), float(t_now), cert).startswith('COMMITTED')
        old_vehicle = copy.deepcopy(self.veh[int(vid)])
        old_queue = list(self.station_data[int(sid)]['queue'])
        old_counts = (self.admitted_charging_vehicle_last, self.admitted_charging_vehicle_total, self.deb_admitted_last, self.deb_admitted_total)
        try:
            self._enter_station(int(vid), int(sid), t_now=float(t_now), deb_admitted=bool(deb_flag))
            snapshot = self.station_snapshot(t_now_override=float(t_now))[int(sid)]
            mismatch = state_mismatch(cert, 0, snapshot, float(t_now), model_signature(self, int(sid)), initial=True)
            if mismatch is not None:
                self._certificate_event('commit_rejected', sid, t_now, mismatch)
                return False
            self._certificate_version += 1
            cert['version'] = self._certificate_version
            self._charging_certificates[int(sid)] = {'certificate': cert, 'cursor': 0, 'digest': stable_digest(cert)}
            self._certificate_event('committed', sid, t_now)
            return True
        except Exception as exc:
            self._certificate_event('commit_error', sid, t_now, repr(exc))
            return False
        finally:
            if int(sid) not in self._charging_certificates or self._charging_certificates[int(sid)]['certificate'] is not cert:
                self.veh[int(vid)] = old_vehicle
                self.station_data[int(sid)]['queue'] = old_queue
                (self.admitted_charging_vehicle_last, self.admitted_charging_vehicle_total, self.deb_admitted_last, self.deb_admitted_total) = old_counts

    def _certified_station_plan(self, sid: int, t_now: float, pack: dict, vehicles: list, scheduler: DEBStationScheduler, station: StationParams) -> tuple[dict, dict | None]:
        """Preserve the old DEB control when it agrees with a live certificate."""
        started = time.perf_counter()
        try:
            holder = self._charging_certificates.get(int(sid))
            signature = model_signature(self, int(sid))
            if holder is not None:
                mismatch = 'certificate_contents_changed' if stable_digest(holder['certificate']) != holder['digest'] else state_mismatch(holder['certificate'], holder['cursor'], pack, t_now, signature)
                if mismatch is not None:
                    self._certificate_event('invalidated', sid, t_now, mismatch)
                    self._charging_certificates.pop(int(sid), None)
                    holder = None
            if holder is None:
                self.certificate_guarantee_state[int(sid)] = {'status': 'RECOVERY', 'reason': 'constructing_current_state_certificate', 't_sec': float(t_now)}
                (verdict, rebuilt) = construct_candidate(scheduler, vehicles, station, int(sid), signature)
                if verdict['status'] == 'VALID' and rebuilt is not None:
                    self._certificate_version += 1
                    rebuilt['version'] = self._certificate_version
                    holder = {'certificate': rebuilt, 'cursor': 0, 'digest': stable_digest(rebuilt)}
                    self._charging_certificates[int(sid)] = holder
                    self._certificate_event('reconstructed', sid, t_now)
                else:
                    self._certificate_event('unprotected', sid, t_now, verdict.get('reason', 'unknown'))
            try:
                plan = scheduler.solve_once(vehicles, station)
            except Exception as exc:
                self.deb_infeasible_last += 1
                self.deb_infeasible_total += 1
                self._certificate_event('solver_failed', sid, t_now, repr(exc))
                self._log_deb_debug('solve_infeasible_no_t_dep_extension', {'station_id': int(sid), 'current_time': float(t_now), 'reason': str(exc), 'queue_len': int(len(self.station_data[sid]['queue'])), 'certificate_backup_available': holder is not None})
                if holder is not None:
                    self._certificate_event('certificate_backup', sid, t_now, repr(exc))
                    self._certificate_plan_source[int(sid)] = 'certificate_backup'
                    return (first_step_plan(holder['certificate'], holder['cursor']), holder)
                if not isinstance(exc, RuntimeError):
                    raise
                self._certificate_plan_source[int(sid)] = 'uncertified_fallback'
                return (self._build_deb_infeasible_fallback_plan(sid, t_now), None)
            if holder is None:
                self._certificate_plan_source[int(sid)] = 'uncertified_deb'
                return (plan, None)
            mismatch = control_mismatch(holder['certificate'], holder['cursor'], plan)
            if mismatch is not None:
                self._certificate_event('control_diverged', sid, t_now, mismatch)
                self._certificate_event('certificate_backup', sid, t_now, mismatch)
                self._certificate_plan_source[int(sid)] = 'certificate_backup'
                return (first_step_plan(holder['certificate'], holder['cursor']), holder)
            self._certificate_event('deb_matched', sid, t_now)
            self._certificate_plan_source[int(sid)] = 'deb_matched'
            return (plan, holder)
        finally:
            self.certificate_online_time_sec += time.perf_counter() - started

    def _shift_station_certificate(self, sid: int, t_next: float, holder: dict | None, executed: dict | None=None) -> None:
        if holder is None:
            return
        started = time.perf_counter()
        try:
            if self._charging_certificates.get(int(sid)) is not holder:
                self._certificate_event('post_execution_invalidated', sid, t_next, 'certificate_version_replaced')
                return
            cert = holder['certificate']
            next_cursor = int(holder['cursor']) + 1
            actual = self.station_snapshot(t_now_override=float(t_next))[int(sid)]
            mismatch = 'certificate_contents_changed' if stable_digest(cert) != holder['digest'] else state_mismatch(cert, next_cursor, actual, float(t_next), model_signature(self, int(sid)))
            if mismatch is None and executed is not None:
                expected = first_step_plan(cert, int(holder['cursor']))
                effective = {vid: executed.get(vid, (0.0, 0.0)) for vid in expected}
                mismatch = control_mismatch(cert, int(holder['cursor']), effective)
                if mismatch is not None:
                    mismatch = 'executed_' + mismatch
            if mismatch is None:
                verdict = suffix_verdict(cert, next_cursor)
                if verdict['status'] != 'VALID':
                    mismatch = 'suffix_' + verdict.get('reason', 'invalid')
            if mismatch is not None:
                self._charging_certificates.pop(int(sid), None)
                self._certificate_event('post_execution_invalidated', sid, t_next, mismatch)
                return
            if next_cursor >= len(cert['steps']):
                self._charging_certificates.pop(int(sid), None)
                self._certificate_event('completed', sid, t_next)
            else:
                holder['cursor'] = next_cursor
                self._certificate_event('shifted', sid, t_next)
        finally:
            self.certificate_online_time_sec += time.perf_counter() - started

    def _apply_soc_threshold_flag_filter(self, vid: int, full_list: List[Dict]) -> List[Dict]:
        v = self.veh[int(vid)]
        soc = float(v['E']) / max(1e-09, float(v['B']))
        threshold = float(getattr(self, 'soc_threshold', 0.2))
        if soc > threshold:
            return full_list
        charge_candidates = [a for a in full_list if a.get('type') == 'charge' and a.get('target', None) is not None]
        if charge_candidates:
            fallback = dict(charge_candidates[0])
        else:
            fallback = {'type': 'idle', 'target': None, 'rank': 0}
        out = []
        for a in full_list:
            typ = a.get('type', 'idle')
            if typ in ('charge', 'idle', 'noop'):
                out.append(a)
                continue
            b = dict(fallback)
            if '_slot_idx' in a:
                b['_slot_idx'] = a['_slot_idx']
            out.append(b)
        return out

    def get_candidate_actions(self, vid: int, shield: SafetyShield, shield_flag: bool, admission_flag: bool=True):
        flag = shield_flag
        v = self.veh[vid]
        if v['locked']:
            return [{'type': 'noop', 'target': None, 'rank': 0}]
        eligible_orders = self.pending
        if self.dcfg.pickup_wait_limit_sec is not None:
            eligible_orders = [o for o in self.pending if self._pickup_window_feasible(v['node'], o)]
        nearby_orders = sorted(eligible_orders, key=lambda o: self._dist_nodes(v['node'], o['pickup_node']))
        order_actions = [{'type': 'order', 'order_id': int(o['id']), 'pickup_node': int(o['pickup_node']), 'drop_node': int(o['drop_node']), 'target': int(o['pickup_node']), 'rank': i, '_slot_idx': i} for (i, o) in enumerate(nearby_orders[:self.slots.K_orders])]
        while len(order_actions) < self.slots.K_orders:
            slot_idx = len(order_actions)
            order_actions.append({'type': 'idle', 'target': None, 'rank': 0, '_slot_idx': slot_idx})
        cand_nodes = self._k_nearest_nodes(v['node'], self.slots.R_reloc + 1)[1:]
        reloc_actions = [{'type': 'reloc', 'target': n, 'rank': i, '_slot_idx': self.slots.K_orders + i} for (i, n) in enumerate(cand_nodes[:self.slots.R_reloc])]
        while len(reloc_actions) < self.slots.R_reloc:
            rank = len(reloc_actions)
            slot_idx = self.slots.K_orders + rank
            reloc_actions.append({'type': 'idle', 'target': None, 'rank': 0, '_slot_idx': slot_idx})
        st_sorted = sorted(range(len(self.stations_idx)), key=lambda sid: self._dist_nodes(v['node'], self.station_data[sid]['node']))
        effective_admission_flag = bool(admission_flag) and bool(self.station_admission_enabled)
        charge_actions = []
        for sid in st_sorted:
            if effective_admission_flag and (not self.station_admission_feasible(vid, int(sid))):
                continue
            i = len(charge_actions)
            if i >= self.slots.F_stations:
                break
            charge_actions.append({'type': 'charge', 'target': int(sid), 'rank': i, '_slot_idx': self.slots.K_orders + self.slots.R_reloc + i})
        while len(charge_actions) < self.slots.F_stations:
            rank = len(charge_actions)
            slot_idx = self.slots.K_orders + self.slots.R_reloc + rank
            charge_actions.append({'type': 'idle', 'target': None, 'rank': 0, '_slot_idx': slot_idx})
        idle_action = [{'type': 'idle', 'target': None, 'rank': 0, '_slot_idx': self.slots.act_dim - 1}]
        full_list = order_actions + reloc_actions + charge_actions + idle_action
        if not bool(shield_flag) and bool(getattr(self, 'soc_threshold_flag', False)):
            full_list = self._apply_soc_threshold_flag_filter(vid, full_list)
        if not flag:
            return full_list
        feasible_actions = shield.filter_and_override(veh_state=v, full_list=full_list)
        return feasible_actions

    def action_to_onehot(self, a: Dict) -> np.ndarray:
        slots = self.slots
        slot_idx = a.get('_slot_idx', None)
        if slot_idx is not None:
            idx = int(max(0, min(int(slot_idx), slots.act_dim - 1)))
        elif a.get('type') == 'order':
            idx = min(int(a.get('rank', 0)), slots.K_orders - 1)
        elif a.get('type') == 'reloc':
            idx = slots.K_orders + min(int(a.get('rank', 0)), slots.R_reloc - 1)
        elif a.get('type') == 'charge':
            idx = slots.K_orders + slots.R_reloc + min(int(a.get('rank', 0)), slots.F_stations - 1)
        else:
            idx = slots.act_dim - 1
        one = np.zeros(slots.act_dim, dtype=np.float32)
        one[idx] = 1.0
        return one

    @staticmethod
    def _rcsc_action_identity(action: Dict) -> Dict:
        keys = ('type', 'target', 'order_id', 'pickup_node', 'drop_node', 'rank', '_slot_idx')
        return {key: action[key] for key in keys if key in action}

    def _rcsc_energy_margins(self, vehicle: Dict, action: Dict) -> Tuple[float, float]:
        node = int(vehicle['node'])
        typ = action.get('type')
        if typ == 'order':
            pickup = int(action['pickup_node'])
            terminal = int(action['drop_node'])
            route = self.predict_energy_quantile({'type': 'move', 'src': node, 'dst': pickup})
            route += self.predict_energy_quantile({'type': 'move', 'src': pickup, 'dst': terminal})
            sid = int(action['_shield_recovery_sid'])
            recovery = self.predict_energy_quantile({'type': 'charge', 'src': terminal, 'target': sid})
            need = route + recovery
        elif typ == 'reloc':
            terminal = int(action['target'])
            route = self.predict_energy_quantile({'type': 'move', 'src': node, 'dst': terminal})
            sid = int(action['_shield_recovery_sid'])
            recovery = self.predict_energy_quantile({'type': 'charge', 'src': terminal, 'target': sid})
            need = route + recovery
        elif typ == 'charge':
            need = self.predict_energy_quantile({'type': 'charge', 'src': node, 'target': action['target']})
        else:
            raise AssertionError(f'RCSC energy check does not support {typ!r}')
        reserve_soc = self.rcsc_direct_charge_reserve_soc if typ == 'charge' else self.rcsc_post_task_reserve_soc
        return rcsc_energy_margins(vehicle['E'], need, vehicle['E_min'], reserve_soc * float(vehicle['B']))

    def _assert_rcsc_dispatch(self, vehicle: Dict, action: Dict) -> None:
        outcome = action.get('_shield_outcome')
        if outcome not in RCSC_OUTCOMES:
            raise AssertionError('Shielded dispatch lacks a valid RCSC outcome')
        original = action.get('_shield_original_action')
        if not isinstance(original, dict) or original.get('_slot_idx') != action.get('_slot_idx'):
            raise AssertionError('RCSC original and executed slots differ')
        typ = action.get('type')
        if outcome == 'fallback_idle':
            if typ not in ('idle', 'noop') or action.get('_shield_status') != 'corrected':
                raise AssertionError('RCSC idle fallback contains a travel action')
            return
        if outcome == 'normal':
            if any((action.get(key) != value for (key, value) in original.items())):
                raise AssertionError('RCSC normal action differs from its original candidate')
            if typ in ('idle', 'noop'):
                return
            if typ not in ('order', 'reloc', 'charge'):
                raise AssertionError('RCSC passed an unchecked action type')
            if action.get('_shield_status') != 'accepted':
                raise AssertionError('RCSC normal travel action lacks final acceptance')
        elif typ != 'charge':
            raise AssertionError('RCSC travel fallback is not a charge action')
        elif action.get('_shield_status') != 'corrected':
            raise AssertionError('RCSC charging fallback lacks correction provenance')
        (basic, reserved) = self._rcsc_energy_margins(vehicle, action)
        logged_reserve = action.get('_shield_operational_reserve_kwh')
        if logged_reserve is None or abs(float(logged_reserve) - (basic - reserved)) > 1e-06:
            raise AssertionError('RCSC action carries an incorrect operational reserve')
        if outcome == 'fallback_emergency':
            sid = int(action['target'])
            if not self._emergency_station_hardware_available(sid):
                raise AssertionError('Emergency station is physically unavailable')
            critical = action.get('_shield_critical_energy_kwh')
            if critical != PHYSICAL_ENERGY_FLOOR_KWH:
                raise AssertionError('Emergency action has an invalid physical energy floor')
            predicted = self.predict_energy_quantile({'type': 'charge', 'src': int(vehicle['node']), 'target': sid})
            emergency_margin = float(vehicle['E']) - float(predicted) - critical
            logged = action.get('_shield_emergency_margin_kwh')
            if not math.isfinite(emergency_margin) or emergency_margin < 0.0:
                raise AssertionError('Emergency route exceeds physical predicted energy')
            if logged is None or abs(float(logged) - emergency_margin) > 1e-06:
                raise AssertionError('Emergency route margin audit is inconsistent')
        required = basic if outcome == 'fallback_basic' else reserved
        if outcome != 'fallback_emergency' and required < 0.0:
            raise AssertionError(f'RCSC {outcome} violates its predicted energy condition')
        if typ == 'charge' and outcome in ('normal', 'fallback_reserved') and self.station_admission_enabled and (self.arrival_capacity_risk(action) > ShieldConfig().risk_threshold):
            raise AssertionError('RCSC reserved charging action exceeds its capacity proxy gate')
        for (key, computed) in (('_shield_basic_margin_kwh', basic), ('_shield_reserved_margin_kwh', reserved)):
            logged = action.get(key)
            if logged is None or abs(float(logged) - computed) > 1e-06:
                raise AssertionError(f'RCSC margin audit is inconsistent: {key}')

    def _take_order(self, oid: int):
        for (i, o) in enumerate(self.pending):
            if o['id'] == oid:
                self.pending.pop(i)
                o['t_assign'] = self.t_sec
                self.active[oid] = o
                return o
        return None

    def _return_order(self, order: dict):
        oid = order['id']
        self.active.pop(oid, None)
        self.pending.append(order)

    def _order_trip_dist_km(self, order: Dict) -> float:
        val = order.get('trip_dist_km', None)
        if val is not None:
            return float(max(0.0, float(val)))
        pu = order.get('pickup_node', None)
        do = order.get('drop_node', None)
        if pu is None or do is None:
            return 0.0
        return float(max(0.0, self._dist_nodes(int(pu), int(do))))

    def _record_generated_order_dist(self, order: Dict) -> None:
        dist = self._order_trip_dist_km(order)
        self._ep_order_dist_sum_km += float(dist)
        self._ep_order_count += 1
        self._last_order_dist_sum_km += float(dist)
        self._last_order_count += 1

    def _record_completed_order_dist(self, order: Optional[Dict]) -> None:
        if order is None or bool(order.get('_order_dist_completed_counted', False)):
            return
        order['_order_dist_completed_counted'] = True
        dist = self._order_trip_dist_km(order)
        self._ep_completed_order_dist_sum_km += float(dist)
        self._ep_completed_order_count += 1
        self._last_completed_order_dist_sum_km += float(dist)
        self._last_completed_order_count += 1

    def _record_canceled_order_dist(self, order: Optional[Dict]) -> None:
        if order is None or bool(order.get('_order_dist_canceled_counted', False)):
            return
        order['_order_dist_canceled_counted'] = True
        dist = self._order_trip_dist_km(order)
        self._ep_canceled_order_dist_sum_km += float(dist)
        self._ep_canceled_order_count += 1
        self._last_canceled_order_dist_sum_km += float(dist)
        self._last_canceled_order_count += 1

    def _complete_order(self, oid: int):
        order = self.active.pop(oid, None)
        self._record_completed_order_dist(order)

    def _cancel_active_order(self, v: Dict, *, count_sla_violation: bool=False):
        """Cancel the currently assigned active order and release the vehicle.

        When ``count_sla_violation`` is True, the event is treated as a capped
        pickup-SLA failure: ``delay_time`` is incremented by the grace-window
        length and ``delayed_last`` is incremented by one for evaluation. The
        training C2 cost is computed only from successfully picked orders.
        """
        self._end_route_audit(v, 'canceled')
        o = v.get('job')
        if o is not None:
            oid = int(o['id'])
            o['t_cancel'] = float(self.t_sec + self.tcfg.dt_upper_sec)
            o['cancel_reason'] = ('pickup_deadline_missed' if self.dcfg.pickup_wait_limit_sec is not None else 'pickup_grace_exceeded') if count_sla_violation else 'canceled'
            self._record_lost_order(o, str(o['cancel_reason']))
            self._record_canceled_order_dist(o)
            self.active.pop(oid, None)
            self.canceled_last += 1
            if count_sla_violation:
                self.delay_time += float(self.dcfg.cancel_grace_min * 60)
                self.delayed_last += 1
        v['mode'] = 'idle'
        v['job'] = None
        v['target'] = None
        v['deadline'] = None
        v['move_dst_node'] = None
        v['move_remain_km'] = 0.0
        v['move_remain_sec'] = 0.0
        v['locked'] = False
        v['route_audit'] = None

    def _start_route_audit(self, v: Dict, action: Dict, order: Optional[Dict]=None) -> None:
        kind = str(action['type'])
        src = int(v['node'])
        parent = v.get('pending_recovery_audit') if kind == 'charge' else None
        v['pending_recovery_audit'] = None
        if kind == 'order':
            pickup = int(order['pickup_node'])
            terminal = int(order['drop_node'])
            predicted = self.predict_energy_quantile({'type': 'move', 'src': src, 'dst': pickup})
            predicted += self.predict_energy_quantile({'type': 'move', 'src': pickup, 'dst': terminal})
        elif kind == 'reloc':
            terminal = int(action['target'])
            predicted = self.predict_energy_quantile({'type': 'move', 'src': src, 'dst': terminal})
        else:
            sid = action['target'] if not isinstance(action.get('target'), tuple) else action['target'][1]
            terminal = int(self.station_data[int(sid)]['node'])
            predicted = self.predict_energy_quantile({'type': 'charge', 'src': src, 'target': int(sid)})
        self._route_audit_sequence += 1
        v['route_audit'] = {'route_id': int(self._route_audit_sequence), 'vehicle_id': int(v['id']), 'action_type': kind, 'start_t_sec': float(self.t_sec), 'start_node': src, 'terminal_node': terminal, 'start_energy_kwh': float(v['E']), 'E_min_kwh': float(v['E_min']), 'predicted_route_kwh': float(predicted), 'predicted_recovery_kwh': float(action.get('_shield_predicted_recovery_kwh', 0.0)), 'planned_recovery_sid': action.get('_shield_recovery_sid'), 'shield_status': str(action.get('_shield_status', 'not_screened')), 'rcsc_outcome': str(action.get('_shield_outcome', 'not_screened')), 'original_action': json.dumps(action.get('_shield_original_action'), sort_keys=True), 'dispatch_slot': action.get('_slot_idx'), 'basic_margin_kwh': action.get('_shield_basic_margin_kwh'), 'reserved_margin_kwh': action.get('_shield_reserved_margin_kwh'), 'emergency_margin_kwh': action.get('_shield_emergency_margin_kwh'), 'critical_energy_kwh': action.get('_shield_critical_energy_kwh'), 'projected_admission': action.get('_shield_projected_admission'), 'operational_reserve_kwh': action.get('_shield_operational_reserve_kwh'), 'shield_reason': str(action.get('_shield_reason', '')), 'shield_fallback_level': str(action.get('_shield_fallback_level', '')), 'parent_recovery': parent, 'selected_station_sid': int(sid) if kind == 'charge' else None, 'actual_kwh': 0.0, 'distance_km': 0.0, 'segments': 0, 'rerouted': False, 'reroute_basic_margin_kwh': None, 'reroute_reserved_margin_kwh': None, 'reroute_target_sid': None, 'counted': False, 'violated': False, 'first_crossing': False, 'unsafe_start': float(v['E']) < float(v['E_min']) - 1e-07}

    def _record_route_movement(self, v: Dict, e_before: float, moved: float, e_consume: float, predicted_segment: float, mode: str) -> None:
        audit = v.get('route_audit')
        if audit is None:
            raise RuntimeError('Moving vehicle has no active route audit')
        audit['actual_kwh'] += float(e_consume)
        audit['distance_km'] += float(moved)
        audit['segments'] += 1
        if not audit['counted']:
            audit['counted'] = True
            self.travel_route_last += 1
            if audit['unsafe_start']:
                self.route_unsafe_start_last += 1
            if audit['shield_status'] == 'accepted' and (not audit['unsafe_start']):
                self.rcsc_accepted_route_last += 1
        if float(v['E']) < float(v['E_min']) - 1e-07 and (not audit['violated']):
            audit['violated'] = True
            self.route_violation_last += 1
            if e_before >= float(v['E_min']) - 1e-07:
                audit['first_crossing'] = True
                self.route_first_crossing_last += 1
                if audit['shield_status'] == 'accepted' and (not audit['unsafe_start']):
                    self.rcsc_accepted_crossing_last += 1
        if self.record_energy_audit:
            self.energy_segment_records_last.append({'route_id': audit['route_id'], 'vehicle_id': audit['vehicle_id'], 't_sec': float(self.t_sec), 'mode': mode, 'distance_km': float(moved), 'energy_kwh': float(e_consume), 'predicted_upper_kwh': float(predicted_segment), 'energy_before_kwh': float(e_before), 'energy_after_kwh': float(v['E']), 'E_min_kwh': float(v['E_min'])})

    def _end_route_audit(self, v: Dict, status: str) -> None:
        audit = v.get('route_audit')
        if audit is None:
            return
        actual = float(audit['actual_kwh'])
        predicted = float(audit['predicted_route_kwh'])
        comparable = bool(audit['counted'] and status == 'completed' and (not audit['rerouted']))
        exceeded = bool(comparable and actual > predicted + 1e-09)
        if comparable:
            self.route_energy_completed_last += 1
            self.route_energy_exceed_last += int(exceeded)
        record = {'route_id': audit['route_id'], 'vehicle_id': audit['vehicle_id'], 'action_type': audit['action_type'], 'status': status, 'start_t_sec': audit['start_t_sec'], 'end_t_sec': float(self.t_sec + self.tcfg.dt_upper_sec), 'start_node': audit['start_node'], 'terminal_node': audit['terminal_node'], 'start_energy_kwh': audit['start_energy_kwh'], 'end_energy_kwh': float(v['E']), 'E_min_kwh': audit['E_min_kwh'], 'distance_km': float(audit['distance_km']), 'energy_kwh': actual, 'predicted_upper_kwh': predicted, 'segments': audit['segments'], 'comparable': comparable, 'bound_exceeded': exceeded, 'route_violation': audit['violated'], 'first_crossing': audit['first_crossing'], 'unsafe_start': audit['unsafe_start'], 'rerouted': audit['rerouted'], 'shield_status': audit['shield_status'], 'shield_reason': audit['shield_reason'], 'rcsc_outcome': audit['rcsc_outcome'], 'original_action': audit['original_action'], 'dispatch_slot': audit['dispatch_slot'], 'basic_margin_kwh': audit['basic_margin_kwh'], 'reserved_margin_kwh': audit['reserved_margin_kwh'], 'emergency_margin_kwh': audit['emergency_margin_kwh'], 'critical_energy_kwh': audit['critical_energy_kwh'], 'projected_admission': audit['projected_admission'], 'operational_reserve_kwh': audit['operational_reserve_kwh'], 'reroute_basic_margin_kwh': audit['reroute_basic_margin_kwh'], 'reroute_reserved_margin_kwh': audit['reroute_reserved_margin_kwh'], 'reroute_target_sid': audit['reroute_target_sid'], 'shield_fallback_level': audit['shield_fallback_level'], 'planned_recovery_sid': audit['planned_recovery_sid'], 'predicted_recovery_kwh': audit['predicted_recovery_kwh'], 'post_task_predicted_access_margin_kwh': float(v['E']) - float(v['E_min']) - float(audit['predicted_recovery_kwh']) if audit['planned_recovery_sid'] is not None and status == 'completed' else None, 'parent_route_id': audit['parent_recovery']['route_id'] if audit['parent_recovery'] is not None else None, 'selected_station_sid': audit['selected_station_sid']}
        if self.record_energy_audit:
            self.route_energy_records_last.append(record)
        if audit['action_type'] in ('order', 'reloc') and status == 'completed' and (audit['planned_recovery_sid'] is not None):
            v['pending_recovery_audit'] = {'route_id': audit['route_id'], 'planned_station_sid': int(audit['planned_recovery_sid']), 'predicted_composite_kwh': predicted + float(audit['predicted_recovery_kwh']), 'actual_task_kwh': actual, 'start_energy_kwh': audit['start_energy_kwh'], 'E_min_kwh': audit['E_min_kwh'], 'task_route_comparable': comparable}
        parent = audit['parent_recovery']
        if audit['action_type'] == 'charge' and parent is not None:
            matched = bool(parent['planned_station_sid'] == audit['selected_station_sid'])
            composite_comparable = bool(status == 'completed' and (not audit['rerouted']) and parent['task_route_comparable'] and matched)
            composite_actual = float(parent['actual_task_kwh']) + actual
            composite_predicted = float(parent['predicted_composite_kwh'])
            composite_exceeded = bool(composite_comparable and composite_actual > composite_predicted + 1e-09)
            if composite_comparable:
                self.composite_energy_completed_last += 1
                self.composite_energy_exceed_last += int(composite_exceeded)
            if self.record_energy_audit:
                self.composite_energy_records_last.append({'task_route_id': parent['route_id'], 'charge_route_id': audit['route_id'], 'vehicle_id': audit['vehicle_id'], 'planned_station_sid': parent['planned_station_sid'], 'selected_station_sid': audit['selected_station_sid'], 'status': status, 'station_matched': matched, 'comparable': composite_comparable, 'bound_exceeded': composite_exceeded, 'energy_kwh': composite_actual, 'predicted_upper_kwh': composite_predicted, 'start_energy_kwh': parent['start_energy_kwh'], 'end_energy_kwh': float(v['E']), 'E_min_kwh': parent['E_min_kwh']})
        v['route_audit'] = None

    def _start_trip(self, v: Dict, dst_node: int):
        dst_node = int(dst_node)
        src = int(v['node'])
        v['move_dst_node'] = dst_node
        v['move_remain_km'] = float(self._dist_nodes(src, dst_node))
        v['move_remain_sec'] = float(self._time_nodes(src, dst_node))

    def _advance_trip(self, v: Dict, dt: int):
        if v['move_dst_node'] is None:
            return (True, 0.0)
        rem_t = float(v.get('move_remain_sec', 0.0))
        rem_d = float(v.get('move_remain_km', 0.0))
        if rem_t <= 1e-09:
            rem_t = rem_d * 1000.0 / max(1e-09, float(self.speed_mps))
            v['move_remain_sec'] = rem_t
        if rem_t <= 1e-09 or rem_d <= 1e-09:
            v['node'] = v['move_dst_node']
            v['move_dst_node'] = None
            v['move_remain_km'] = 0.0
            v['move_remain_sec'] = 0.0
            return (True, rem_d)
        if dt >= rem_t:
            moved = rem_d
            v['node'] = v['move_dst_node']
            v['move_dst_node'] = None
            v['move_remain_km'] = 0.0
            v['move_remain_sec'] = 0.0
            return (True, moved)
        frac = float(dt) / rem_t
        moved = rem_d * frac
        v['move_remain_km'] = rem_d - moved
        v['move_remain_sec'] = rem_t - float(dt)
        return (False, moved)

    def _pickup_window_eta_sec(self, src: int, order: Dict) -> float:
        """Earliest executable coarse-boundary pickup within this order's deadline.
        Uses the same trip initialization/advance rules; no RNG or real-state writes.
        Returning inf means no arrival by this deadline, not mathematical unreachability.
        """
        deadline = float(order['pickup_deadline'])
        remaining = deadline - float(self.t_sec)
        dt = int(self.tcfg.dt_upper_sec)
        if not math.isfinite(remaining) or remaining < dt:
            return float('inf')
        probe = {'node': int(src)}
        self._start_trip(probe, int(order['pickup_node']))
        elapsed = 0
        while elapsed + dt <= remaining:
            (arrived, _) = self._advance_trip(probe, dt)
            elapsed += dt
            if arrived:
                return float(elapsed)
        return float('inf')

    def _pickup_window_feasible(self, src: int, order: Dict) -> bool:
        return float(self.t_sec) + self._pickup_window_eta_sec(src, order) <= float(order['pickup_deadline'])

    def _effective_pickup_deadline(self, order: Dict) -> float:
        ddl = float(order['pickup_deadline'])
        if self.dcfg.pickup_wait_limit_sec is not None:
            return ddl
        return ddl + float(self.dcfg.cancel_grace_min * 60)

    def _expire_pending(self):
        t = self.t_sec
        (keep, canceled) = ([], 0)
        for o in self.pending:
            wait_min = (t - o['t_create']) / 60.0
            if self.dcfg.pickup_wait_limit_sec is not None:
                ddl_passed = t >= float(o['pickup_deadline'])
                too_long = False
            else:
                ddl_passed = t > o['pickup_deadline'] + self.dcfg.cancel_grace_min * 60
                too_long = wait_min >= self.dcfg.cancel_after_min
            if ddl_passed or too_long:
                self._record_lost_order(o, 'pending_expired' if ddl_passed else 'pending_wait_timeout')
                self._record_canceled_order_dist(o)
                canceled += 1
            else:
                keep.append(o)
        self.pending = keep
        self.canceled_last = canceled

    def canceled_last_step(self) -> int:
        return int(self.canceled_last)

    def served_last_step(self) -> int:
        return int(self.served_last)

    def delayed_last_step(self) -> int:
        return int(self.delayed_last)

    def deplete_last_step(self) -> int:
        return int(self.deplete_last)

    def route_deplete_last_step(self) -> int:
        return int(self.route_deplete_last)

    def travel_task_last_step(self) -> int:
        return int(self.travel_task_last)

    def travel_route_last_step(self) -> int:
        return int(self.travel_route_last)

    def route_violation_last_step(self) -> int:
        return int(self.route_violation_last)

    def route_unsafe_start_last_step(self) -> int:
        return int(self.route_unsafe_start_last)

    def route_first_crossing_last_step(self) -> int:
        return int(self.route_first_crossing_last)

    def route_energy_completed_last_step(self) -> int:
        return int(self.route_energy_completed_last)

    def route_energy_exceed_last_step(self) -> int:
        return int(self.route_energy_exceed_last)

    def composite_energy_completed_last_step(self) -> int:
        return int(self.composite_energy_completed_last)

    def composite_energy_exceed_last_step(self) -> int:
        return int(self.composite_energy_exceed_last)

    def rcsc_accepted_route_last_step(self) -> int:
        return int(self.rcsc_accepted_route_last)

    def rcsc_accepted_crossing_last_step(self) -> int:
        return int(self.rcsc_accepted_crossing_last)

    def physical_deplete_last_step(self) -> int:
        return int(self.physical_deplete_last)

    def delay_time_step(self) -> float:
        return float(self.delay_time)

    def pickup_response_time_step(self) -> float:
        return float(getattr(self, 'pickup_response_last', 0.0))

    def pickup_response_count_step(self) -> int:
        return int(getattr(self, 'pickup_response_count_last', 0))

    def charged_last_step(self) -> int:
        return int(self.charged_last)

    def depart_last_step(self) -> int:
        return int(getattr(self, 'depart_last', 0))

    def depart_ready_last_step(self) -> int:
        return int(getattr(self, 'depart_ready_last', 0))

    def depart_deficit_last_step(self) -> float:
        return float(getattr(self, 'depart_deficit_last', 0.0))

    def dep_deadline_check_last_step(self) -> int:
        return int(getattr(self, 'dep_deadline_check_last', 0))

    def dep_ready_deadline_last_step(self) -> int:
        return int(getattr(self, 'dep_ready_deadline_last', 0))

    def dep_deadline_deficit_last_step(self) -> float:
        return float(getattr(self, 'dep_deadline_deficit_last', 0.0))

    def dep_delay_sec_last_step(self) -> float:
        return float(getattr(self, 'dep_delay_sec_last', 0.0))

    def admitted_charging_vehicle_last_step(self) -> int:
        return int(getattr(self, 'admitted_charging_vehicle_last', 0))

    def admission_attempt_last_step(self) -> int:
        return int(getattr(self, 'admission_attempt_last', 0))

    def admission_rejection_last_step(self) -> int:
        return int(getattr(self, 'admission_rejection_last', 0))

    def admission_reroute_last_step(self) -> int:
        return int(getattr(self, 'admission_reroute_last', 0))

    def admission_no_station_last_step(self) -> int:
        return int(getattr(self, 'admission_no_station_last', 0))

    def deb_admitted_last_step(self) -> int:
        return int(getattr(self, 'deb_admitted_last', 0))

    def deb_target_check_last_step(self) -> int:
        return int(getattr(self, 'deb_target_check_last', 0))

    def deb_target_ready_last_step(self) -> int:
        return int(getattr(self, 'deb_target_ready_last', 0))

    def admission_open_sessions(self) -> Dict[str, int]:
        active = [v for v in self.veh.values() if v.get('station_sid') is not None]
        deb_active = [v for v in active if v.get('deb_admitted_session', False)]
        return {'station_unchecked': sum((not v.get('target_departure_checked', False) for v in active)), 'deb_unchecked': sum((not v.get('target_departure_checked', False) for v in deb_active)), 'deb_checked': sum((bool(v.get('target_departure_checked', False)) for v in deb_active))}

    def target_departure_check_last_step(self) -> int:
        return int(getattr(self, 'target_departure_check_last', 0))

    def on_time_departure_readiness_last_step(self) -> int:
        return int(getattr(self, 'on_time_departure_readiness_last', 0))

    def departure_energy_deficit_at_t_dep_last_step(self) -> float:
        return float(getattr(self, 'departure_energy_deficit_at_t_dep_last', 0.0))

    def soc_at_t_dep_sum_last_step(self) -> float:
        return float(getattr(self, 'soc_at_t_dep_sum_last', 0.0))

    def soc_at_t_dep_count_last_step(self) -> int:
        return int(getattr(self, 'soc_at_t_dep_count_last', 0))

    def charging_cost_last_step(self) -> float:
        return float(getattr(self, 'charging_cost_last', 0.0))

    def departure_soc_sum_last_step(self) -> float:
        return float(getattr(self, 'departure_soc_sum_last', 0.0))

    def departure_soc_count_last_step(self) -> int:
        return int(getattr(self, 'departure_soc_count_last', 0))

    def over_target_energy_last_step(self) -> float:
        return float(getattr(self, 'over_target_energy_last', 0.0))

    def deb_infeasible_last_step(self) -> int:
        return int(getattr(self, 'deb_infeasible_last', 0))

    def deb_next_step_violation_last_step(self) -> int:
        return int(getattr(self, 'deb_next_step_violation_last', 0))

    def deb_queued_boundary_violation_last_step(self) -> int:
        return int(getattr(self, 'deb_queued_boundary_violation_last', 0))

    def departure_readiness_failure_last_step(self) -> int:
        return int(getattr(self, 'departure_readiness_failure_last', 0))

    def departure_energy_deficit_last_step(self) -> float:
        return float(getattr(self, 'departure_energy_deficit_last', 0.0))

    def deb_debug_events_last_step(self) -> int:
        return int(getattr(self, 'deb_debug_events_last', 0))

    def t_dep_debug_events_last_step(self) -> int:
        return int(getattr(self, 't_dep_debug_events_last', 0))

    def _tod_multiplier(self) -> float:
        """按 24h 小时画像给出倍率，并叠加分钟级微波动。"""
        minute = self.t_sec // 60
        hour = int(minute % 1440 // 60)
        base = float(self.dcfg.profile_24h[hour])
        m = int(minute % 60)
        wave = 1.0 + (0.6 * math.sin(2 * math.pi * m / 15.0) + 0.4 * math.sin(2 * math.pi * m / 7.0 + 1.3))
        return max(0.05, base * wave)

    def _update_burst(self) -> float:
        """AR(1) 突发因子，返回 e^{burst}，作为乘法噪声。"""
        self.burst = self.dcfg.burst_phi * self.burst + self.dcfg.burst_sigma * np.random.randn()
        return math.exp(self.burst)

    def _gamma_poisson(self, lam: float, k: float) -> int:
        """Gamma–Poisson 混合（负二项等价形式）：先采 λ' 再 Poisson(λ')。"""
        if lam <= 0.0:
            return 0
        lam_prime = np.random.gamma(shape=max(0.001, k), scale=lam / max(1e-06, k))
        return int(np.random.poisson(lam_prime))

    def _rand_point_near(self, node_idx: int, radius_km: float) -> int:
        """Pick a node within radius_km of node_idx.
        - road-network: shortest-path distance (km)
        - legacy grid: use embedded coordinates (Euclidean)
        """
        if getattr(self, '_sp_dist_km', None) is not None:
            node_idx = int(node_idx)
            radius_km = float(radius_km)
            d = self._sp_dist_km[node_idx, :].astype(np.float64)
            cand = np.where(d <= max(1e-09, radius_km))[0]
            if cand.size == 0:
                return node_idx
            sigma = max(1e-06, radius_km / 2.5)
            w = np.exp(-0.5 * (d[cand] / sigma) ** 2).astype(np.float64)
            w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
            s = float(w.sum())
            if not np.isfinite(s) or s <= 0.0:
                return int(np.random.choice(cand))
            w /= s
            w[-1] = 1.0 - float(w[:-1].sum())
            if w[-1] < 0.0:
                w = np.maximum(w, 0.0)
                s2 = float(w.sum())
                if s2 <= 0.0:
                    return int(np.random.choice(cand))
                w /= s2
                w[-1] = 1.0 - float(w[:-1].sum())
            return int(np.random.choice(cand, p=w))
        (x0, y0) = self.nodes[node_idx]
        r = min(radius_km, abs(np.random.rayleigh(scale=max(1e-06, radius_km / 2.5))))
        theta = np.random.uniform(0, 2 * math.pi)
        x = x0 + r * math.cos(theta)
        y = y0 + r * math.sin(theta)
        (best, bestd) = (0, 1e+18)
        for (i, (xi, yi)) in enumerate(self.nodes):
            dd = (xi - x) * (xi - x) + (yi - y) * (yi - y)
            if dd < bestd:
                (bestd, best) = (dd, i)
        return best

    def _sample_drop_near(self, pu_idx: int, mean_km: float) -> int:
        """以指数分布半径在取货点附近采样目的地（短途偏好）。"""
        pu_idx = int(pu_idx)
        mean_km = float(mean_km)
        if getattr(self, '_sp_dist_km', None) is not None:
            d = self._sp_dist_km[pu_idx, :].astype(np.float64)
            mask = np.isfinite(d)
            mask[pu_idx] = False
            cand = np.where(mask)[0]
            if cand.size == 0:
                cand = np.array([i for i in range(self.n_nodes) if i != pu_idx], dtype=np.int32)
                return int(np.random.choice(cand)) if cand.size > 0 else pu_idx
            dist = d[cand]
            scale = max(1e-06, mean_km)
            w = np.exp(-dist / scale)
            w = np.clip(w, 0, None)
            w_sum = np.sum(w)
            if w_sum <= 0:
                return int(np.random.choice(cand))
            w /= w_sum
            return int(np.random.choice(cand, p=w))
        cand = [i for i in range(self.n_nodes) if i != pu_idx]
        if not cand:
            return pu_idx
        d = np.asarray([self._dist_nodes(pu_idx, i) for i in cand], dtype=np.float64)
        scale = max(1e-06, mean_km)
        w = np.exp(-d / scale)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        if float(w.sum()) <= 0.0:
            return int(np.random.choice(cand))
        w = w / float(w.sum())
        return int(np.random.choice(cand, p=w))

    def _generate_orders(self, dt: int):
        """
        非齐次 + 过度离散 + 空间热点 + 短途偏好 的到达生成器。
        Uses an isolated demand RNG seed so that demand generation is invariant
        across different trained policies under the same environment seed.
        """
        rng_state = np.random.get_state()
        demand_seed = int(getattr(self, '_demand_seed_base', int(self.tcfg.seed) + 1000000)) + int(getattr(self, '_demand_call_idx', 0))
        np.random.seed(demand_seed)
        try:
            lam_step = self.dcfg.lam_base * self.fcfg.N * (dt / 60.0)
            n_new = self._gamma_poisson(lam_step, self.dcfg.overdisp_k)
            self.arrivaled_last = int(n_new)
            self.avg_order_length = 0.0
            length = 0.0
            orders = []
            for _ in range(n_new):
                pu = int(np.random.randint(0, self.n_nodes))
                do = self._sample_drop_near(pu, self.dcfg.short_trip_mean_km)
                min_d = float(getattr(self.dcfg, 'order_min_dist_km', 1.0))
                max_d = float(getattr(self.dcfg, 'order_max_dist_km', 8.0))
                dist_km = self._dist_nodes(pu, do)
                tries = 0
                while (dist_km < min_d or dist_km > max_d) and tries < 5:
                    do = self._sample_drop_near(pu, self.dcfg.short_trip_mean_km)
                    dist_km = self._dist_nodes(pu, do)
                    tries += 1
                if self.dcfg.pickup_wait_limit_sec is None:
                    slack = np.random.randint(*self.dcfg.deadline_slack_min)
                    ddl = self.t_sec + slack * 60
                else:
                    ddl = float(self.t_sec) + float(self.dcfg.pickup_wait_limit_sec)
                order = {'id': self.order_id, 'pickup_node': pu, 'drop_node': do, 'trip_dist_km': float(max(0.0, dist_km)), 'pickup_deadline': ddl, 'request_time': self.t_sec, 'earliest_pickup': self.t_sec, 't_create': self.t_sec}
                self.pending.append(order)
                self._record_generated_order_dist(order)
                self.order_id += 1
                length += dist_km
                orders.append(order)
            self.avg_order_length = length / n_new if n_new > 0.1 else 0.0
            return orders
        finally:
            self._demand_call_idx = int(getattr(self, '_demand_call_idx', 0)) + 1
            np.random.set_state(rng_state)

    def arrivals_last_step(self) -> int:
        return int(self.arrivaled_last)

    def avg_order_length_step(self) -> float:
        return float(self.avg_order_length)

    def order_dist_sum_km_step(self) -> float:
        return float(getattr(self, '_last_order_dist_sum_km', 0.0))

    def order_count_step(self) -> int:
        return int(getattr(self, '_last_order_count', 0))

    def completed_order_dist_sum_km_step(self) -> float:
        return float(getattr(self, '_last_completed_order_dist_sum_km', 0.0))

    def completed_order_count_step(self) -> int:
        return int(getattr(self, '_last_completed_order_count', 0))

    def canceled_order_dist_sum_km_step(self) -> float:
        return float(getattr(self, '_last_canceled_order_dist_sum_km', 0.0))

    def canceled_order_count_step(self) -> int:
        return int(getattr(self, '_last_canceled_order_count', 0))

    def avg_order_dist_km(self) -> float:
        return float(getattr(self, '_ep_order_dist_sum_km', 0.0) / max(1, int(getattr(self, '_ep_order_count', 0))))

    def avg_completed_order_dist_km(self) -> float:
        return float(getattr(self, '_ep_completed_order_dist_sum_km', 0.0) / max(1, int(getattr(self, '_ep_completed_order_count', 0))))

    def avg_canceled_order_dist_km(self) -> float:
        return float(getattr(self, '_ep_canceled_order_dist_sum_km', 0.0) / max(1, int(getattr(self, '_ep_canceled_order_count', 0))))

    def leadtime_stats(self):

        def stats(q):
            if len(q) == 0:
                return (0.0, 0.0, 0.0)
            arr = np.array(q, dtype=np.float32)
            return (float(arr.mean()), float(np.percentile(arr, 50)), float(np.percentile(arr, 95)))
        (m1, p50, p95) = stats(self.lead_hist)
        (m2, _, _) = stats(self.wait_hist)
        (m3, _, _) = stats(self.inveh_hist)
        return {'lead_avg': m1, 'lead_p50': p50, 'lead_p95': p95, 'wait_avg': m2, 'inveh_avg': m3}

    def _demand_stats(self) -> Tuple[float, float]:
        n = len(self.pending)
        denom = self.fcfg.N * 0.3 + 1e-09
        mean = min(1.0, n / denom)
        var = mean * (1.0 - mean)
        return (float(mean), float(var))

    def _dist_nodes(self, i: int, j: int) -> float:
        if getattr(self, '_sp_dist_km', None) is not None:
            return float(self._sp_dist_km[int(i), int(j)])
        (xi, yi) = self.nodes[i]
        (xj, yj) = self.nodes[j]
        return math.hypot(xi - xj, yi - yj)

    def _time_nodes(self, i: int, j: int) -> float:
        if getattr(self, '_sp_time_sec', None) is not None:
            return float(self._sp_time_sec[int(i), int(j)])
        dist_km = self._dist_nodes(int(i), int(j))
        return float(dist_km) * 1000.0 / max(1e-09, float(self.speed_mps))

    def _k_nearest_nodes(self, node: int, k: int) -> List[int]:
        d = [(i, self._dist_nodes(node, i)) for i in range(self.n_nodes)]
        d.sort(key=lambda x: x[1])
        return [i for (i, _) in d[:k]]

    def _nearest_station_dist(self, node: int) -> Tuple[float, int]:
        sids = list(range(len(self.stations_idx)))
        dists = [(sid, self._dist_nodes(node, self.station_data[sid]['node'])) for sid in sids]
        (sid, d) = min(dists, key=lambda x: x[1])
        return (d, sid)

    def _free_port_ratio(self) -> float:
        free = 0
        total = 0
        for sid in self.station_data:
            qlen = len(self.station_data[sid]['queue'])
            total += self.scfg.ports_per_station
            free += max(0, self.scfg.ports_per_station - qlen)
        return free / max(1, total)

    def _avg_queue(self) -> float:
        q = [len(self.station_data[sid]['queue']) for sid in self.station_data]
        return float(np.mean(q)) if q else 0.0

    def _var_queue(self) -> float:
        q = [len(self.station_data[sid]['queue']) for sid in self.station_data]
        return float(np.var(q)) if q else 0.0

    def _mean_free_cap(self) -> float:
        caps = [self.station_data[sid]['P_cs_max'] for sid in self.station_data]
        return float(np.mean(caps)) if caps else 0.0

    def _var_free_cap(self) -> float:
        caps = [self.station_data[sid]['P_cs_max'] for sid in self.station_data]
        return float(np.var(caps)) if caps else 0.0

    def _capacity_risk_proxy(self, action: Dict) -> float:
        if action['type'] != 'charge':
            return 0.0
        return self.arrival_capacity_risk(action)

    def arrival_capacity_risk(self, action: dict) -> float:
        if action.get('type') != 'charge':
            return 0.0
        sid = action.get('target', None)
        if isinstance(sid, tuple):
            sid = sid[1]
        if sid is None or sid not in self.station_data:
            return 0.0
        qlen = len(self.station_data[int(sid)]['queue'])
        cap_ports = self.scfg.ports_per_station
        return 1.0 if qlen >= cap_ports else qlen / max(1.0, cap_ports)

    def nearest_station(self, node_j: int) -> int:
        sids = list(range(len(self.stations_idx)))
        return min(sids, key=lambda k: self._dist_nodes(node_j, self.station_data[k]['node']))

    def _z_of_quantile(self, q: float) -> float:
        """正态分位的近似，用于能耗分位估计。"""
        q = min(max(q, 1e-09), 1 - 1e-09)
        a = 0.147
        x = 2 * q - 1
        ln = math.log(1 - x * x)
        first = 2 / (math.pi * a) + ln / 2
        second = ln / a
        erfinv_approx = math.copysign(math.sqrt(math.sqrt(first * first - second) - first), x)
        return math.sqrt(2.0) * erfinv_approx

    def predict_energy_quantile(self, action: dict, q: Optional[float]=None) -> float:
        """Conservative traction-energy estimate for one route segment."""
        src = action.get('src', None)
        dst = action.get('dst', None)
        if action.get('type') == 'order' and dst is None:
            dst = action.get('pickup_node', dst)
        if action.get('type') == 'charge':
            sid = action.get('target', None)
            if isinstance(sid, tuple):
                sid = sid[1]
            if sid is not None and sid in self.station_data:
                dst = self.station_data[int(sid)]['node']
        if src is None or dst is None:
            return 0.0
        dist_km = self._dist_nodes(int(src), int(dst))
        q = float(self.fcfg.energy_quantile_level if q is None else q)
        if self.fcfg.energy_upper_multiplier is None:
            mult = 1.0 + self._z_of_quantile(q) * self.fcfg.energy_predictor_sigma
        else:
            if abs(q - float(self.fcfg.energy_quantile_level)) > 1e-09:
                raise ValueError('Energy quantile differs from the loaded calibration level')
            mult = float(self.fcfg.energy_upper_multiplier)
        return max(0.0, dist_km * self.fcfg.kwh_per_km * mult)

    def predict_time_quantile(self, action: dict, q: float=0.95) -> float:
        """动作所需行驶时间的 conservative 分位估计（秒）。"""
        src = action.get('src', None)
        dst = action.get('dst', None)
        if action.get('type') == 'order' and dst is None:
            dst = action.get('pickup_node', dst)
        if action.get('type') == 'charge':
            sid = action.get('target', None)
            if isinstance(sid, tuple):
                sid = sid[1]
            if sid is not None and sid in self.station_data:
                dst = self.station_data[int(sid)]['node']
        if src is None or dst is None:
            return 0.0
        t_sec = self._time_nodes(int(src), int(dst))
        z = self._z_of_quantile(q)
        mult = 1.0 + z * self.t_sigma
        return max(0.0, t_sec * mult)

    def cost_thresholds(self) -> List[float]:
        return [self.costs.d1_deplete, self.costs.d2_sla, self.costs.d3_cap]

    def _station_service_power_limit(self) -> float:
        per_port = float(self.scfg.P_cs_max) / max(1, int(self.scfg.ports_per_station))
        return max(1e-09, min(float(self.scfg.P_c_max), per_port))

    def _charging_target_at_arrival(self, capacity: float, energy: float) -> float:
        target_soc = float(np.clip(getattr(self.scfg, 'target_soc', 0.8), 0.0, 1.0))
        return min(capacity, max(energy, target_soc * capacity))

    def _assign_station_contract(self, vid: int, sid: int, queue_pos: int, *, t_now: float | None=None) -> None:
        """Assign a strict DEB charging contract when a vehicle enters a station.

        T_dep is generated at station admission from actual arrival energy,
        target energy, conservative per-port power, and the current FCFS station
        workload, then aligned to the lower charging-control grid. The same
        E_tar/T_dep pair is used by DEB and no-DEB; only DEB uses it for
        continuation-feasible admission and dynamic boundaries.
        """
        vid = int(vid)
        sid = int(sid)
        v = self.veh[vid]
        t0 = float(self.t_sec if t_now is None else t_now)
        B = float(v['B'])
        E_now = float(v['E'])
        E_tar = self._charging_target_at_arrival(B, E_now)
        T_dep_sched = self.estimate_nominal_T_dep(sid, int(queue_pos), t0)
        candidate_core = {'id': vid, 'E': E_now, 'E_tar': float(E_tar), 'B': B, 'T_arr': t0}
        entries = []
        for qvid in list(self.station_data[sid].get('queue', [])):
            qvid = int(qvid)
            if qvid == vid:
                entries.append(candidate_core)
            elif qvid in self.veh:
                qv = self.veh[qvid]
                qB = float(qv['B'])
                qE = float(qv['E'])
                qtar = qv.get('E_tar', None)
                if qtar is None:
                    qtar = self._charging_target_at_arrival(qB, qE)
                entries.append({'id': qvid, 'E': qE, 'E_tar': float(qtar), 'B': qB, 'T_arr': float(qv.get('station_enter_t', t0) or t0)})
        if not any((int(item['id']) == vid for item in entries)):
            entries.append(candidate_core)
        T_dep = self._queue_contract_schedule(sid, entries, t0).get(vid, T_dep_sched)
        v['station_sid'] = sid
        v['station_enter_t'] = t0
        v['E_tar'] = float(E_tar)
        v['T_dep_sched'] = float(T_dep_sched)
        v['T_dep'] = float(T_dep)
        v['dep_deadline_checked'] = False
        v['deb_control_deadline_checked'] = False
        v['target_departure_checked'] = False

    def _repair_station_contracts_for_feasibility(self, sid: int, t_now: float) -> None:
        """Deprecated guard: do not extend T_dep silently during execution."""
        sid = int(sid)
        if sid not in self.station_data or not self.station_data[sid].get('queue'):
            return
        self._log_deb_debug('deprecated_t_dep_repair_skipped', {'station_id': int(sid), 'current_time': float(t_now), 'queue_len': int(len(self.station_data[sid].get('queue', [])))})

    def _enter_station(self, vid: int, sid: int, *, t_now: Optional[float]=None, deb_admitted: bool=False) -> None:
        if sid not in self.station_data:
            return
        for (s, sd) in self.station_data.items():
            if vid in sd['queue']:
                try:
                    sd['queue'].remove(vid)
                except ValueError:
                    pass
        q = self.station_data[sid]['queue']
        if vid not in q:
            q.append(vid)
        if self.adaptive_deb_enabled:
            self.veh[int(vid)]['charge_arrival_energy'] = float(self.veh[int(vid)]['E'])
        queue_pos = max(0, q.index(vid))
        self._assign_station_contract(vid, sid, queue_pos, t_now=float(self.t_sec if t_now is None else t_now))
        self.admitted_charging_vehicle_last += 1
        self.admitted_charging_vehicle_total += 1
        self.veh[vid]['deb_admitted_session'] = bool(deb_admitted)
        if deb_admitted:
            self.deb_admitted_last += 1
            self.deb_admitted_total += 1

    def _build_deb_infeasible_fallback_plan(self, sid: int, t_now: float) -> Dict[int, Tuple[float, float]]:
        """Best-effort diagnostic fallback without changing T_dep.

        This is reached only after strict DEB feasibility failed despite prior
        admission screening. It keeps the original T_dep fixed, allocates as much
        feasible charging power as possible to FCFS active vehicles, and lets the
        debug/failure metrics expose the infeasible state.
        """
        sid = int(sid)
        queue = [int(vid) for vid in self.station_data[sid].get('queue', []) if int(vid) in self.veh and (self.veh[int(vid)].get('station_enter_t', None) is None or float(self.veh[int(vid)]['station_enter_t']) <= float(t_now) + 1e-09)]
        active = queue[:max(0, int(self.scfg.ports_per_station))]
        remaining = float(self.station_data[sid].get('P_cs_max', self.scfg.P_cs_max))
        out: Dict[int, Tuple[float, float]] = {int(vid): (0.0, 0.0) for vid in queue}
        for vid in active:
            if remaining <= 1e-09:
                break
            req = self._deb_next_step_requirement(self.veh[int(vid)], float(t_now), station_id=sid)
            p = min(float(req['P_max']), max(float(req['P_req']), 0.0), remaining)
            if p <= 1e-09 and (not charging_departure_ready(self.veh[int(vid)].get('E', 0.0), self.veh[int(vid)].get('E_tar', 0.0))):
                p = min(float(req['P_max']), remaining)
            out[int(vid)] = (float(max(0.0, p)), 0.0)
            remaining -= float(max(0.0, p))
        return out

    def _fixed_no_deb_per_port_power(self, sid: int) -> float:
        P_cap = float(self.station_data[int(sid)].get('P_cs_max', self.scfg.P_cs_max))
        ports = max(1, int(self.scfg.ports_per_station))
        ratio = float(getattr(self.scfg, 'no_deb_power_ratio', getattr(self.scfg, 't_dep_power_chi', 0.8)))
        ratio = max(0.0, min(1.0, ratio))
        return float(max(0.0, min(float(self.scfg.P_c_max), ratio * P_cap / float(ports))))

    def _build_fixed_no_deb_charging_plan(self, sid: int, vehicles: list) -> Dict[int, Tuple[float, float]]:
        """Build a fixed-power FCFS no-DEB charging plan for one station."""
        charging_plan: Dict[int, Tuple[float, float]] = {}
        per_port_power = self._fixed_no_deb_per_port_power(int(sid))
        for item in vehicles:
            vid = int(item['id'])
            v_state = self.veh.get(vid, None)
            if v_state is None:
                continue
            if not bool(item.get('is_serviceable', False)):
                charging_plan[vid] = (0.0, 0.0)
                continue
            if v_state.get('fixed_charge_power', None) is None:
                v_state['fixed_charge_power'] = float(per_port_power)
            E_now = float(v_state['E'])
            B = float(v_state['B'])
            E_tar = v_state.get('E_tar', None)
            if E_tar is None:
                E_tar = min(B, max(E_now, float(self.scfg.target_soc) * B))
            P_fix = float(v_state.get('fixed_charge_power', per_port_power))
            if not charging_departure_ready(E_now, E_tar):
                charging_plan[vid] = (P_fix, 0.0)
            else:
                charging_plan[vid] = (0.0, 0.0)
        total_requested = sum((float(Pc) for (Pc, _) in charging_plan.values()))
        P_cap = float(self.station_data[int(sid)].get('P_cs_max', self.scfg.P_cs_max))
        if total_requested > P_cap + 1e-07:
            raise RuntimeError(f'Fixed no-DEB charging violates station capacity before execution: station={sid}, total_requested={total_requested:.6f}, P_cap={P_cap:.6f}')
        return charging_plan

    def _record_depletion_if_needed(self, vid: int) -> None:
        """Count route-level depletion once per vehicle per upper step.

        Depletion is defined consistently with the paper as E_i < E_min, not as
        a fixed 3% SoC emergency threshold.
        """
        vid = int(vid)
        if not hasattr(self, '_depleted_vehicles_this_step'):
            self._depleted_vehicles_this_step = set()
        if vid not in self.veh or vid in self._depleted_vehicles_this_step:
            return
        v = self.veh[vid]
        if float(v.get('E', 0.0)) < float(v.get('E_min', 0.0)) - 1e-07:
            self.deplete_last += 1
            self._depleted_vehicles_this_step.add(vid)

    def _record_physical_depletion_if_needed(self, vid: int) -> None:
        """Count physical battery exhaustion once per vehicle per upper step.

        Physical depletion means E_i <= 0, which is different from the
        route-level safety violation E_i < E_min.
        """
        vid = int(vid)
        if not hasattr(self, '_physical_depleted_vehicles_this_step'):
            self._physical_depleted_vehicles_this_step = set()
        if vid not in self.veh or vid in self._physical_depleted_vehicles_this_step:
            return
        v = self.veh[vid]
        if float(v.get('E', 0.0)) <= 1e-07:
            self.physical_deplete_last += 1
            self.physical_deplete_total += 1
            self._physical_depleted_vehicles_this_step.add(vid)

    def find_feasible_station_on_arrival(self, vid: int, exclude_sid: Optional[int]=None, *, t_now: Optional[float]=None) -> Optional[int]:
        """Find a reachable station that still passes DEB admission at arrival time."""
        vid = int(vid)
        if vid not in self.veh:
            return None
        v = self.veh[vid]
        node = int(v['node'])
        base_time = float(self.t_sec if t_now is None else t_now)
        candidates = sorted(range(len(self.stations_idx)), key=lambda sid: self._dist_nodes(node, self.station_data[int(sid)]['node']))
        for sid in candidates:
            sid = int(sid)
            if exclude_sid is not None and sid == int(exclude_sid):
                continue
            (e_to_station, basic_margin) = self._arrival_reroute_energy_budget(v, sid)
            if not math.isfinite(basic_margin) or basic_margin < 0.0:
                continue
            t_to_station = self.predict_time_quantile({'type': 'charge', 'src': node, 'target': sid})
            if self.station_admission_feasible(vid, sid, t_arr=base_time + float(t_to_station), E_arr=max(0.0, float(v['E']) - float(e_to_station))):
                return sid
        return None

    def _arrival_reroute_energy_budget(self, vehicle: Dict, sid: int) -> Tuple[float, float]:
        predicted = float(self.predict_energy_quantile({'type': 'charge', 'src': int(vehicle['node']), 'target': int(sid)}))
        basic_margin = float(vehicle['E']) - float(vehicle['E_min']) - predicted
        return (predicted, basic_margin)

    @staticmethod
    def _admission_diagnostic_category(stage: str, reason: str) -> str:
        if stage == 'REQUEST_CHECK':
            return 'REQUEST_CHECK'
        if reason == 'below_minimum_energy':
            return 'INITIAL_STATE'
        if reason == 'station_cumulative_deadline_infeasible':
            return 'RESOURCE'
        if 'deadline' in reason or reason in ('departure_energy_deficit', 'strict_departure_deficit'):
            return 'DEADLINE'
        if reason in ('queued_vehicle_next_step_infeasible_without_port', 'vehicle_next_step_power_infeasible', 'station_next_step_power_infeasible', 'transformer_power_limit', 'vehicle_power_limit', 'power_without_port'):
            return 'RESOURCE'
        if stage == 'PLAN_CONSTRUCTION':
            return 'PLAN_CONSTRUCTION'
        if stage == 'CERTIFICATE_VALIDATION':
            return 'CERTIFICATE_VALIDATION'
        if stage == 'COMMIT':
            return 'COMMIT'
        return 'OTHER' if reason else 'UNKNOWN'

    def _waiting_resource_signature(self) -> tuple:
        """Only changes capable of changing a joint station plan trigger a retry.

        Charging energy and certificate cursor are intentionally excluded: their
        ordinary progression is not a new admission opportunity by itself.
        """
        return tuple(((int(sid), int(self.station_data[sid]['node']), float(self.station_data[sid]['P_cs_max']), int(self.scfg.ports_per_station), float(self.scfg.P_c_max), str(self.certificate_guarantee_state[int(sid)]['status']), tuple(((int(vid), float(self.veh[int(vid)].get('E_tar') or 0.0), float(self.veh[int(vid)].get('T_dep') or 0.0)) for vid in self.station_data[sid]['queue']))) for sid in sorted(self.station_data)))

    def _rejected_vehicle_event(self, vid: int, t_now: float, kind: str, reason: str='') -> None:
        v = self.veh[int(vid)]
        record = {'t_sec': float(t_now), 'vehicle_id': int(vid), 'event': str(kind), 'reason': str(reason), 'mode': str(v['mode']), 'energy_kwh': float(v['E']), 'station_id': (v.get('waiting_for_admission') or {}).get('station_id')}
        self.rejected_vehicle_events.append(record)
        self.rejected_vehicle_events_last.append(record)

    def _enter_unadmitted_waiting(self, vid: int, sid: int, t_now: float, reason: str) -> None:
        """Abstract off-queue wait; no port, FCFS position, or charging contract."""
        v = self.veh[int(vid)]
        if any((int(vid) in station['queue'] for station in self.station_data.values())):
            raise AssertionError('unadmitted vehicle cannot occupy a certified queue')
        v['mode'] = 'WAITING_FOR_ADMISSION' if float(v['E']) > 0.0 else 'UNSERVICEABLE'
        v['target'] = ('station', int(sid))
        v['job'] = None
        v['deadline'] = None
        v['move_dst_node'] = None
        v['move_remain_km'] = 0.0
        v['move_remain_sec'] = 0.0
        v['locked'] = True
        v['waiting_for_admission'] = {'station_id': int(sid), 'since_t_sec': float(t_now), 'resource_signature': self._waiting_resource_signature(), 'request_count': 1, 'last_reason': str(reason), 'no_executable_replenishment_path_current': True, 'recovery_status': 'WAITING_RESOURCE_EVENT' if float(v['E']) > 0.0 else 'PHYSICALLY_DEPLETED'}
        self._rejected_vehicle_event(vid, t_now, 'waiting_started' if float(v['E']) > 0.0 else 'physical_depletion', reason)

    def _retry_waiting_vehicle(self, vid: int, t_now: float) -> None:
        """Recheck only on a station/contract event, using actual boundary state."""
        v = self.veh[int(vid)]
        wait = v.get('waiting_for_admission')
        if v['mode'] != 'WAITING_FOR_ADMISSION' or wait is None:
            return
        if float(v['E']) <= 0.0:
            v['mode'] = 'UNSERVICEABLE'
            wait['recovery_status'] = 'PHYSICALLY_DEPLETED'
            self._rejected_vehicle_event(vid, t_now, 'physical_depletion')
            return
        current = self._waiting_resource_signature()
        if current == wait['resource_signature']:
            return
        sid = int(wait['station_id'])
        wait['request_count'] += 1
        self.admission_attempt_last += 1
        self.admission_attempt_total += 1
        trace = {}
        started = time.perf_counter()
        accepted = admission.enabled(self) or self.station_admission_feasible(int(vid), sid, t_arr=float(t_now), E_arr=float(v['E']), trace_out=trace)
        self.deb_online_time_sec_last += time.perf_counter() - started
        reason = str(trace.get('reason', ''))
        if accepted:
            try:
                (verdict, cert) = self._arrival_certificate(int(vid), sid, float(t_now), float(v['E']))
                accepted = bool(verdict.get('status') == 'VALID' and cert is not None and self._commit_arrival_certificate(int(vid), sid, float(t_now), cert, True))
                reason = str(verdict.get('reason', '')) if not accepted else ''
            except Exception as exc:
                accepted = False
                reason = repr(exc)
        if accepted:
            v = self.veh[int(vid)]
            v['mode'] = 'at_station'
            v['target'] = ('station', sid)
            v['locked'] = True
            v['waiting_for_admission'] = None
            self._rejected_vehicle_event(vid, t_now, 'admitted_after_wait', f"wait_sec={float(t_now) - float(wait['since_t_sec'])}")
            return
        v = self.veh[int(vid)]
        wait = v['waiting_for_admission']
        self.admission_rejection_last += 1
        self.admission_rejection_total += 1
        started = time.perf_counter()
        alternate = self.find_feasible_station_on_arrival(int(vid), exclude_sid=sid, t_now=float(t_now))
        self.deb_online_time_sec_last += time.perf_counter() - started
        if alternate is not None:
            (energy, margin) = self._arrival_reroute_energy_budget(v, int(alternate))
            if not math.isfinite(margin) or margin < 0.0:
                raise AssertionError('waiting reroute failed route-energy check')
            self.admission_reroute_last += 1
            self.admission_reroute_total += 1
            v['mode'] = 'to_station'
            v['target'] = ('station', int(alternate))
            v['waiting_for_admission'] = None
            self._start_trip(v, self.station_data[int(alternate)]['node'])
            v['locked'] = True
            self._rejected_vehicle_event(vid, t_now, 'rerouted_after_wait', f'predicted_kwh={energy};margin_kwh={margin}')
            return
        wait['resource_signature'] = self._waiting_resource_signature()
        wait['last_reason'] = reason
        self._rejected_vehicle_event(vid, t_now, 'retry_rejected', reason)

    def _process_unadmitted_waiting(self, t_now: float) -> None:
        if not (self.adaptive_deb_enabled and self.rejected_waiting_enabled):
            return
        for vid in sorted(self.veh):
            self._retry_waiting_vehicle(int(vid), float(t_now))

    @staticmethod
    def _return_unadmitted_vehicle_to_idle(vehicle: Dict) -> None:
        """Complete an arrival without leaving the vehicle locked or in transit."""
        vehicle['mode'] = 'idle'
        vehicle['target'] = None
        vehicle['job'] = None
        vehicle['deadline'] = None
        vehicle['move_dst_node'] = None
        vehicle['move_remain_km'] = 0.0
        vehicle['move_remain_sec'] = 0.0
        vehicle['locked'] = False

    def _satisfied_station_arrival_target(self, vehicle, sid, step_end_t, energy, rcsc_record):
        """Recognize a screened, stationary charge trip that needs no session."""
        audit = vehicle.get('route_audit') or {}
        station_node = self.station_data[sid]['node']
        if not rcsc_record or rcsc_record['low_energy_emergency_stop'] or audit.get('rcsc_outcome') not in ('normal', 'fallback_reserved', 'fallback_basic') or (audit.get('action_type') != 'charge') or audit.get('rerouted') or (audit.get('selected_station_sid') != sid) or (audit.get('start_t_sec') != step_end_t - self.tcfg.dt_upper_sec) or (audit.get('start_node') != station_node) or (vehicle['node'] != station_node) or (audit.get('distance_km') != 0.0) or (audit.get('actual_kwh') != 0.0) or (vehicle.get('target') != ('station', sid)) or (vehicle.get('move_dst_node') is not None) or (vehicle['move_remain_km'] != 0.0) or (vehicle['move_remain_sec'] != 0.0):
            return None
        if vehicle.get('deb_admitted_session') or any((vehicle.get(key) is not None for key in ('job', 'deadline', 'station_sid', 'station_enter_t', 'T_dep', 'T_dep_sched', 'E_tar', 'fixed_charge_power', 'charge_arrival_energy', 'waiting_for_admission'))):
            return None
        (capacity, e_min) = (float(vehicle['B']), float(vehicle['E_min']))
        aux = self.fcfg.aux_kwh_per_h * (self.tcfg.dt_upper_sec / 3600.0)
        if not all((math.isfinite(x) for x in (energy, capacity, e_min, aux))) or not 0.0 < energy <= capacity or energy != float(vehicle['E']) or (aux < 0.0) or (energy - aux < e_min):
            return None
        target = self._charging_target_at_arrival(capacity, energy)
        return target if charging_departure_ready(energy, target) else None

    def _resolve_station_arrival(self, vid: int, sid: int, *, step_end_t: float, arrival_energy: float, deb_flag: bool, rcsc_records_by_vid: Dict[int, Dict]) -> None:
        """Resolve a completed charge trip on the post-charging coarse boundary."""
        v = self.veh[int(vid)]
        if v['mode'] != 'to_station' or any((int(vid) in station['queue'] for station in self.station_data.values())):
            raise AssertionError('Charge arrival was already resolved')
        if not math.isclose(float(v['E']), float(arrival_energy), rel_tol=0.0, abs_tol=1e-10):
            raise AssertionError('Charge arrival energy changed before boundary admission')
        if self.adaptive_deb_enabled and (not (deb_flag and self.station_admission_enabled and self.certificate_maintenance_enabled and self.use_full_horizon_admission)):
            raise AssertionError('adaptive-DEB arrival requires certified full-horizon admission')
        diagnostic = None
        if self.record_admission_diagnostics:
            origin = v.get('route_audit') or {}
            station = self.station_data[int(sid)]
            queue_ids = [int(item) for item in station['queue']]
            context = self.admission_diagnostic_context
            diagnostic = {'run_id': context.get('run_id', ''), 'training_seed': context.get('training_seed', ''), 'evaluation_seed': context.get('evaluation_seed', ''), 'request_id': f"{int(step_end_t)}:{int(vid)}:{origin.get('route_id', 'none')}", 't_sec': float(step_end_t), 'coarse_boundary_index': int(round(float(step_end_t) / self.tcfg.dt_upper_sec)), 'fine_boundary_index': int(round(float(step_end_t) / self.tcfg.dt_lower_sec)), 'vehicle_id': int(vid), 'station_id': int(sid), 'origin_route_id': origin.get('route_id'), 'origin_dispatch_t_sec': origin.get('start_t_sec'), 'original_action': origin.get('original_action', ''), 'rcsc_outcome': origin.get('rcsc_outcome', ''), 'arrival_energy_kwh': float(arrival_energy), 'E_min_kwh': float(v['E_min']), 'arrival_below_E_min': float(arrival_energy) < float(v['E_min']), 'candidate_target_kwh': None, 'candidate_deadline_sec': None, 'arrival_node': int(v['node']), 'route_distance_km': float(origin.get('distance_km', 0.0)), 'zero_distance_request': float(origin.get('distance_km', 0.0)) <= 1e-09, 'arrival_mode': str(v['mode']), 'station_queue_ids': json.dumps(queue_ids), 'station_state_json': json.dumps([{'vehicle_id': item, 'E': float(self.veh[item]['E']), 'E_tar': float(self.veh[item]['E_tar']) if self.veh[item].get('E_tar') is not None else None, 'T_dep': float(self.veh[item]['T_dep']) if self.veh[item].get('T_dep') is not None else None} for item in queue_ids], sort_keys=True), 'admitted_vehicle_count': len(queue_ids), 'available_ports': max(0, int(self.scfg.ports_per_station) - len(queue_ids)), 'physical_single_vehicle_power_kw': float(self.scfg.P_c_max), 'station_transformer_capacity_kw': float(station['P_cs_max']), 'station_certificate_state': self.certificate_guarantee_state[int(sid)]['status'], 'pre_screen_status': 'NOT_EVALUATED', 'pre_screen_reason': '', 'pre_screen_report_json': '', 'plan_construction_status': 'NOT_EVALUATED', 'certificate_validation_status': 'NOT_EVALUATED', 'certificate_validation_reason': '', 'commit_status': 'NOT_EVALUATED', 'commit_reason': '', 'first_failure_stage': '', 'first_failure_category': '', 'first_failure_reason': '', 'first_failure_source': '', 'post_mode': '', 'post_energy_kwh': None, 'final_execution': '', 'admission_result': ''}
        if getattr(self, '_b8_skip_satisfied_arrival', False) and admission.enabled(self, deb_flag):
            rcsc_record = rcsc_records_by_vid.get(int(vid))
            target = self._satisfied_station_arrival_target(v, int(sid), step_end_t, arrival_energy, rcsc_record)
            if target is not None:
                self._return_unadmitted_vehicle_to_idle(v)
                self._end_route_audit(v, 'completed')
                rcsc_record['execution_status'] = 'charging_not_needed_already_satisfied'
                rcsc_record['final_executed_action'] = '{"type": "idle"}'
                if diagnostic is not None:
                    diagnostic.update(candidate_target_kwh=target, admission_result='not_needed', final_execution='safe_idle_already_satisfied', post_mode=v['mode'], post_energy_kwh=float(v['E']))
                    self.admission_diagnostic_records_last.append(diagnostic)
                return
        if self.station_admission_enabled:
            _deb_t0 = time.perf_counter()
            self.admission_attempt_last += 1
            self.admission_attempt_total += 1
            screen_trace = {} if diagnostic is not None else None
            if admission.enabled(self, deb_flag):
                admitted_on_arrival = True
                if diagnostic is not None:
                    diagnostic['pre_screen_status'] = 'JOINT_PLAN_REQUIRED'
            elif screen_trace is None:
                admitted_on_arrival = self.station_admission_feasible(int(vid), int(sid), t_arr=float(step_end_t), E_arr=float(arrival_energy))
            else:
                admitted_on_arrival = self.station_admission_feasible(int(vid), int(sid), t_arr=float(step_end_t), E_arr=float(arrival_energy), trace_out=screen_trace)
                diagnostic['pre_screen_status'] = screen_trace.get('status', 'UNKNOWN')
                diagnostic['pre_screen_reason'] = screen_trace.get('reason', '')
                diagnostic['pre_screen_report_json'] = json.dumps(screen_trace.get('report', {}), sort_keys=True, default=str)
                diagnostic['candidate_target_kwh'] = screen_trace.get('candidate_target_kwh')
                diagnostic['candidate_deadline_sec'] = screen_trace.get('candidate_deadline_sec')
                if not admitted_on_arrival:
                    reason = str(screen_trace.get('reason', ''))
                    diagnostic['first_failure_stage'] = 'REQUEST_CHECK' if reason == 'unknown_vehicle_or_station' else 'PRE_SCREEN'
                    diagnostic['first_failure_reason'] = reason or 'screen_failed_without_reason'
                    diagnostic['first_failure_category'] = self._admission_diagnostic_category(diagnostic['first_failure_stage'], reason)
                    diagnostic['first_failure_source'] = 'env.py:station_admission_feasible;deb_scheduler.py:check_horizon_feasible'
            self.deb_online_time_sec_last += float(time.perf_counter() - _deb_t0)
            certificate_required = bool(deb_flag and self.certificate_maintenance_enabled and self.use_full_horizon_admission)
            if admitted_on_arrival and certificate_required:
                try:
                    (verdict, certificate) = self._arrival_certificate(int(vid), int(sid), float(step_end_t), float(arrival_energy))
                    if diagnostic is not None:
                        reason = str(verdict.get('reason', ''))
                        diagnostic['plan_construction_status'] = 'FAIL' if reason == 'admission_simulation_rejected' else 'ERROR' if reason == 'candidate_construction_error' else 'PASS'
                        diagnostic['certificate_validation_status'] = 'NOT_EVALUATED' if reason == 'admission_simulation_rejected' else 'UNKNOWN' if reason == 'candidate_construction_error' else verdict.get('status', 'UNKNOWN')
                        diagnostic['certificate_validation_reason'] = reason if diagnostic['certificate_validation_status'] != 'NOT_EVALUATED' else ''
                        if verdict.get('status') != 'VALID' or certificate is None:
                            stage = 'PLAN_CONSTRUCTION' if reason in ('admission_simulation_rejected', 'candidate_construction_error') else 'CERTIFICATE_VALIDATION'
                            diagnostic['first_failure_stage'] = stage
                            diagnostic['first_failure_reason'] = reason or 'invalid_certificate_without_reason'
                            diagnostic['first_failure_category'] = self._admission_diagnostic_category(stage, reason)
                            diagnostic['first_failure_source'] = 'charging_certificate.py:construct_candidate' if stage == 'PLAN_CONSTRUCTION' else 'd3c1_certificate.py:verify_certificate'
                    if verdict['status'] != 'VALID' or certificate is None:
                        admitted_on_arrival = False
                        self._certificate_event('candidate_rejected', sid, step_end_t, verdict.get('reason', 'unknown'))
                    else:
                        prior_events = len(self.certificate_events) if diagnostic is not None else 0
                        admitted_on_arrival = self._commit_arrival_certificate(int(vid), int(sid), float(step_end_t), certificate, bool(deb_flag))
                        if diagnostic is not None:
                            diagnostic['commit_status'] = 'PASS' if admitted_on_arrival else 'FAIL'
                            if not admitted_on_arrival:
                                commit_events = self.certificate_events[prior_events:]
                                reason = str(commit_events[-1]['reason']) if commit_events else 'commit_failed_without_reason'
                                diagnostic['commit_reason'] = reason
                                diagnostic['first_failure_stage'] = 'COMMIT'
                                diagnostic['first_failure_reason'] = reason
                                diagnostic['first_failure_category'] = 'COMMIT'
                                diagnostic['first_failure_source'] = 'env.py:_commit_arrival_certificate'
                        v = self.veh[int(vid)]
                except Exception as exc:
                    admitted_on_arrival = False
                    self._certificate_event('candidate_error', sid, step_end_t, repr(exc))
                    if diagnostic is not None:
                        diagnostic['plan_construction_status'] = 'ERROR'
                        diagnostic['first_failure_stage'] = 'PLAN_CONSTRUCTION'
                        diagnostic['first_failure_reason'] = repr(exc)
                        diagnostic['first_failure_category'] = 'PLAN_CONSTRUCTION'
                        diagnostic['first_failure_source'] = 'env.py:_resolve_station_arrival'
            if not admitted_on_arrival:
                self.admission_rejection_last += 1
                self.admission_rejection_total += 1
                _deb_t0 = time.perf_counter()
                sid2 = self.find_feasible_station_on_arrival(int(vid), exclude_sid=int(sid), t_now=float(step_end_t))
                self.deb_online_time_sec_last += float(time.perf_counter() - _deb_t0)
                origin_audit = v.get('route_audit') or {}
                e_new = None
                basic_new = None
                reserved_new = None
                new_queue_len = None
                if sid2 is not None:
                    (e_new, basic_new) = self._arrival_reroute_energy_budget(v, int(sid2))
                    reserved_new = basic_new - self.rcsc_direct_charge_reserve_soc * float(v['B'])
                    new_queue_len = len(self.station_data[int(sid2)]['queue'])
                    if not math.isfinite(basic_new) or basic_new < 0.0:
                        raise AssertionError('Arrival reroute violates basic predicted energy safety')
                reroute_record = {'t_sec': float(step_end_t), 'vehicle_id': int(vid), 'origin_route_id': origin_audit.get('route_id'), 'origin_dispatch_t_sec': origin_audit.get('start_t_sec'), 'origin_rcsc_outcome': origin_audit.get('rcsc_outcome', 'not_screened'), 'origin_start_energy_kwh': origin_audit.get('start_energy_kwh'), 'origin_basic_margin_kwh': origin_audit.get('basic_margin_kwh'), 'origin_reserved_margin_kwh': origin_audit.get('reserved_margin_kwh'), 'rejected_station_sid': int(sid), 'rejected_station_queue_len': len(self.station_data[int(sid)]['queue']), 'arrival_energy_kwh': float(v['E']), 'E_min_kwh': float(v['E_min']), 'new_station_sid': int(sid2) if sid2 is not None else None, 'new_station_queue_len': new_queue_len, 'new_station_predicted_kwh': e_new, 'new_basic_margin_kwh': basic_new, 'new_reserved_margin_kwh': reserved_new, 'new_operational_reserve_kwh': self.rcsc_direct_charge_reserve_soc * float(v['B']) if sid2 is not None else None, 'new_station_capacity_proxy': self.arrival_capacity_risk({'type': 'charge', 'target': int(sid2)}) if sid2 is not None else None, 'new_station_screen_passed': sid2 is not None, 'rerouted': sid2 is not None, 'final_execution': 'reroute_reserved_energy' if reserved_new is not None and reserved_new >= 0.0 else 'reroute_basic_energy' if sid2 is not None else 'idle_no_station'}
                self.rcsc_reroute_records_last.append(reroute_record)
                if diagnostic is not None:
                    diagnostic['final_execution'] = reroute_record['final_execution']
                if sid2 is not None:
                    self.admission_reroute_last += 1
                    self.admission_reroute_total += 1
                    v['mode'] = 'to_station'
                    v['target'] = ('station', int(sid2))
                    v['job'] = None
                    v['deadline'] = None
                    self._start_trip(v, self.station_data[int(sid2)]['node'])
                    v['locked'] = True
                    if v.get('route_audit') is not None:
                        v['route_audit']['rerouted'] = True
                        v['route_audit']['reroute_basic_margin_kwh'] = basic_new
                        v['route_audit']['reroute_reserved_margin_kwh'] = reserved_new
                        v['route_audit']['reroute_target_sid'] = int(sid2)
                    if int(vid) in rcsc_records_by_vid:
                        rcsc_records_by_vid[int(vid)]['execution_status'] = 'reroute_scheduled'
                        rcsc_records_by_vid[int(vid)]['final_executed_action'] = json.dumps({'type': 'charge', 'target': int(sid2)}, sort_keys=True)
                elif self.adaptive_deb_enabled and self.rejected_waiting_enabled:
                    self.admission_no_station_last += 1
                    self.admission_no_station_total += 1
                    self._enter_unadmitted_waiting(int(vid), int(sid), float(step_end_t), str((diagnostic or {}).get('first_failure_reason', 'admission_rejected')))
                    if int(vid) in rcsc_records_by_vid:
                        rcsc_records_by_vid[int(vid)]['execution_status'] = 'admission_rejected_waiting'
                        rcsc_records_by_vid[int(vid)]['final_executed_action'] = '{"type": "WAITING_FOR_ADMISSION"}'
                    self._end_route_audit(v, 'admission_rejected')
                else:
                    self.admission_no_station_last += 1
                    self.admission_no_station_total += 1
                    self._return_unadmitted_vehicle_to_idle(v)
                    if int(vid) in rcsc_records_by_vid:
                        rcsc_records_by_vid[int(vid)]['execution_status'] = 'admission_rejected_idle'
                        rcsc_records_by_vid[int(vid)]['final_executed_action'] = '{"type": "idle"}'
                    self._end_route_audit(v, 'admission_rejected')
            else:
                if not certificate_required:
                    self._enter_station(int(vid), int(sid), t_now=float(step_end_t), deb_admitted=bool(deb_flag))
                v['mode'] = 'at_station'
                v['target'] = ('station', int(sid))
                v['locked'] = True
                self._end_route_audit(v, 'completed')
                if diagnostic is not None:
                    diagnostic['final_execution'] = 'admitted'
        else:
            self._enter_station(int(vid), int(sid), t_now=float(step_end_t))
            v['mode'] = 'at_station'
            v['target'] = ('station', int(sid))
            v['locked'] = True
            self._end_route_audit(v, 'completed')
            if diagnostic is not None:
                diagnostic['final_execution'] = 'admission_disabled'
        if diagnostic is not None:
            actual = self.veh[int(vid)]
            diagnostic['post_mode'] = str(actual['mode'])
            diagnostic['post_energy_kwh'] = float(actual['E'])
            diagnostic['admission_result'] = 'accepted' if actual['mode'] == 'at_station' else 'rejected'
            self.admission_diagnostic_records_last.append(diagnostic)

    def summary(self) -> str:
        return f'[t={self.t_sec / 60:.1f}min],  N={len(self.veh)},  pending={len(self.pending)},  active={len(self.active)},  stations={len(self.station_data)}'

    def _reset_aux_cost_buffers(self) -> None:
        self._step_wait_tracker = ChargingWaitTracker(len(self.veh), int(self.tcfg.dt_upper_sec // self.tcfg.dt_lower_sec))
        self._step_req_orders = self._collect_required_orders()
        self._step_lost_orders: List[Dict] = []
        self._step_picked_orders: List[Dict] = []
        self._step_station_pressure: Dict[int, List[float]] = {int(sid): [] for sid in self.station_data.keys()}
        self._step_total_distance = 0.0
        self._step_non_revenue_distance = 0.0

    def _collect_required_orders(self) -> List[Dict]:
        """Orders that still require pickup handling at this upper step."""
        req_orders: List[Dict] = []
        seen = set()
        t_now = float(self.t_sec)
        grace = float(self.dcfg.cancel_grace_min * 60)

        def maybe_add(order: Dict) -> None:
            oid = int(order.get('id', -1))
            if oid in seen:
                return
            ddl = order.get('pickup_deadline', None)
            if ddl is None or t_now <= float(ddl) + grace:
                seen.add(oid)
                req_orders.append(order)
        for order in list(getattr(self, 'pending', [])):
            maybe_add(order)
        for order in list(getattr(self, 'active', {}).values()):
            if order.get('t_pickup', None) is None:
                maybe_add(order)
        return req_orders

    def _record_lost_order(self, order: Optional[Dict], reason: str) -> None:
        if order is None:
            return
        if getattr(self, '_step_lost_orders', None) is None:
            self._step_lost_orders = []
        if bool(order.get('_lost_counted', False)):
            return
        order['_lost_counted'] = True
        order['lost_reason'] = str(reason)
        order['t_lost'] = float(order.get('t_cancel', self.t_sec))
        self._step_lost_orders.append(order)

    def _record_picked_order(self, order: Optional[Dict], pickup_t: float) -> None:
        if order is None:
            return
        if getattr(self, '_step_picked_orders', None) is None:
            self._step_picked_orders = []
        request_t = float(order.get('request_time', order.get('t_create', pickup_t)))
        pickup_response = max(0.0, float(pickup_t) - request_t)
        order['t_pickup'] = float(pickup_t)
        order['pickup_response_sec'] = float(pickup_response)
        self.pickup_response_last += float(pickup_response)
        self.pickup_response_count_last += 1
        self.pickup_response_total += float(pickup_response)
        self.pickup_response_count_total += 1
        self._step_picked_orders.append(order)

    def _record_charging_resource_pressure(self, sid: int, executed: Optional[Dict[int, Tuple[float, float]]]=None) -> None:
        sid = int(sid)
        if getattr(self, '_step_station_pressure', None) is None:
            self._step_station_pressure = {int(k): [] for k in self.station_data.keys()}
        executed = executed or {}
        ports = max(1, int(getattr(self.scfg, 'ports_per_station', 1)))
        station = self.station_data.get(sid, {})
        p_cap = max(1e-06, float(station.get('P_cs_max', getattr(self.scfg, 'P_cs_max', 1.0))))
        occupied_ports = len(executed)
        total_power = sum((max(0.0, float(pc)) for (pc, _) in executed.values()))
        occ_ratio = float(occupied_ports) / float(ports)
        power_ratio = float(total_power) / p_cap
        pressure = float(getattr(self.costs, 'press_w_occ', 0.5)) * max(0.0, occ_ratio - float(getattr(self.costs, 'press_occ_threshold', 0.8))) + float(getattr(self.costs, 'press_w_power', 0.5)) * max(0.0, power_ratio - float(getattr(self.costs, 'press_power_threshold', 0.8)))
        self._step_station_pressure.setdefault(sid, []).append(float(max(0.0, pressure)))

    def _compute_c1_non_revenue_mileage(self) -> float:
        """C1: ratio of non-revenue mileage to total vehicle mileage."""
        eps = 1e-06
        total_dist = float(getattr(self, '_step_total_distance', 0.0))
        non_rev_dist = float(getattr(self, '_step_non_revenue_distance', 0.0))
        if total_dist <= eps:
            return 0.0
        c1 = max(0.0, non_rev_dist) / max(eps, total_dist)
        return float(c1)

    def _compute_c2_service_response(self) -> float:
        """
        C2: Service response cost.
        This cost measures normalized pickup response time for orders picked up
        in the current dispatch interval. It is more sensitive than pure
        lateness, because it increases with passenger waiting time even before
        the pickup deadline is violated.
        """
        picked_orders = list(getattr(self, '_step_picked_orders', []))
        if not picked_orders:
            return 0.0
        default_window_sec = max(1e-06, float(getattr(self.costs, 'pickup_window_sec', getattr(self.costs, 'Lmax_sec', 180.0))))
        response_sum = 0.0
        valid_count = 0
        for order in picked_orders:
            pickup_t = order.get('t_pickup', order.get('pickup_time', None))
            req_t = order.get('request_time', order.get('t_request', order.get('release_time', order.get('e_j', order.get('earliest_pickup', None)))))
            ddl = order.get('pickup_deadline', order.get('latest_pickup', order.get('l_j', None)))
            if pickup_t is None or req_t is None:
                continue
            pickup_t = float(pickup_t)
            req_t = float(req_t)
            if ddl is not None:
                window_sec = max(1e-06, float(ddl) - req_t)
            else:
                window_sec = default_window_sec
            wait_time = max(0.0, pickup_t - req_t)
            response_sum += wait_time / window_sec
            valid_count += 1
        return float(max(0.0, response_sum / max(1, valid_count)))

    def _compute_c2_service_lateness(self) -> float:
        """Backward-compatible wrapper for the new service-response C2."""
        return self._compute_c2_service_response()

    def _compute_c3_charging_resource_pressure(self) -> float:
        pressure_by_station = getattr(self, '_step_station_pressure', {})
        if not pressure_by_station:
            return 0.0
        max_pressure = 0.0
        for pressures in pressure_by_station.values():
            if not pressures:
                avg_pressure = 0.0
            else:
                avg_pressure = float(sum(pressures) / max(1, len(pressures)))
            max_pressure = max(max_pressure, avg_pressure)
        return float(max(0.0, max_pressure))

    def _build_aux_cost_info(self, c1: float, c2: float, c3: float) -> Dict[str, float]:
        return {'C1_non_revenue_mileage': float(c1), 'C2_pickup_response': float(c2), 'C3_charging_waiting': float(c3), 'C3_wait_admitted': float(self._step_wait_tracker.summary()['admitted']), 'C3_wait_unadmitted': float(self._step_wait_tracker.summary()['unadmitted']), 'C3_charging_resource_pressure_diagnostic': self._compute_c3_charging_resource_pressure(), 'JC1_non_revenue_mileage': float(c1), 'JC2_pickup_response': float(c2), 'JC3_charging_waiting': float(c3), 'non_revenue_distance': float(getattr(self, '_step_non_revenue_distance', 0.0)), 'total_travel_distance': float(getattr(self, '_step_total_distance', 0.0)), 'num_req_orders': float(len(getattr(self, '_step_req_orders', []))), 'num_lost_orders': float(len(getattr(self, '_step_lost_orders', []))), 'num_picked_orders': float(len(getattr(self, '_step_picked_orders', [])))}

    def _account_deb_power(self, sid, executed, hours_lower, energy_by_sid, r_dict, C3):
        sum_Pc_exec = 0.0
        sum_Pd_exec = 0.0
        for (vid, (Pc, Pd)) in executed.items():
            v = self.veh.get(int(vid), None)
            if v is None:
                continue
            self.veh[vid]['last_charge_power'] = float(Pc)
            sum_Pc_exec += float(Pc)
            sum_Pd_exec += float(Pd)
            charge_cost = float(Pc) * hours_lower * float(self.scfg.price_buy)
            r_dict[vid] -= charge_cost
            self.charging_cost_last += float(charge_cost)
            self.charging_cost_total += float(charge_cost)
            C3[vid] += float(Pc)
        self._record_charging_resource_pressure(sid, executed)
        self._station_energy_acc_kwh[sid] += float(sum_Pc_exec) * hours_lower
        energy_by_sid[sid]['buy_kwh'] += sum_Pc_exec * hours_lower
        energy_by_sid[sid]['sell_kwh'] += sum_Pd_exec * hours_lower

    def _run_deb_lower_steps(self, r_dict, C3):
        """Shared by traffic step and deterministic station-only integration tests."""
        if admission.enabled(self):
            return self._run_r4c2_lower_steps(r_dict, C3)
        r_ratio = int(self.tcfg.dt_upper_sec // self.tcfg.dt_lower_sec)
        hours_lower = self.tcfg.dt_lower_sec / 3600.0
        deb_by_sid = {sid: DEBStationScheduler(dt_seconds=self.tcfg.dt_lower_sec, ports=self.scfg.ports_per_station, max_active=self.scfg.ports_per_station, extra_buffer_kappa=float(getattr(self.scfg, 'deb_extra_buffer_kappa', 0.2)), deb_power_chi=float(getattr(self.scfg, 'deb_power_chi', 0.8)), proactive_to_target=bool(getattr(self.scfg, 'deb_proactive_to_target', True))) for sid in self.station_data.keys()}
        last_plan: Dict[int, Dict[int, Tuple[float, float]]] = {sid: {} for sid in self.station_data.keys()}
        energy_by_sid = {sid: {'buy_kwh': 0.0, 'sell_kwh': 0.0} for sid in self.station_data.keys()}
        K = 1
        for sub in range(r_ratio):
            t_now = self.t_sec + float(sub) * float(self.tcfg.dt_lower_sec)
            for sid in self.station_data:
                self._release_ready_station_vehicles(sid, t_now, deb_mode=True)
            self._step_wait_tracker.begin_fine(sub, [vid for (vid, v) in self.veh.items() if v.get('mode') == 'WAITING_FOR_ADMISSION'])
            do_solve = sub % K == 0
            if do_solve:
                _deb_t0 = time.perf_counter()
                stations = self.station_snapshot(t_now_override=t_now)
                self.deb_online_time_sec_last += float(time.perf_counter() - _deb_t0)
            else:
                stations = None
            for sid in self.station_data.keys():
                if len(self.station_data[sid]['queue']) == 0:
                    if sid in self._charging_certificates:
                        self._charging_certificates.pop(sid, None)
                        self._certificate_event('completed', sid, t_now)
                    else:
                        self.certificate_guarantee_state[int(sid)] = {'status': 'EMPTY', 'reason': 'no_committed_vehicle', 't_sec': float(t_now)}
                    last_plan[sid] = {}
                    self._record_charging_resource_pressure(sid, {})
                    continue
                certificate_holder = None
                if do_solve:
                    pack = stations[sid]
                    vehicles = []
                    for v in pack['vehicles']:
                        batt = BatteryParams(**v['batt'])
                        vehicles.append({'id': v['id'], 'E': v['E'], 'E_min': v.get('E_min', 0.0), 'T_dep': v['T_dep'], 'E_tar': v['E_tar'], 'batt': batt, 't_now': t_now, 'P_c_max': self.scfg.P_c_max})
                        if self.adaptive_deb_enabled:
                            vehicles[-1].update({'E_min_op': float(v['E_min_op']), 'E_arr': float(v['E_arr']), 'charge_mode': v['charge_mode']})
                    _deb_t0 = time.perf_counter()
                    if self.certificate_maintenance_enabled and self.station_admission_enabled and self.use_full_horizon_admission:
                        (plan, certificate_holder) = self._certified_station_plan(sid, t_now, pack, vehicles, deb_by_sid[sid], StationParams(**pack['station_params']))
                    else:
                        try:
                            plan = deb_by_sid[sid].solve_once(vehicles, StationParams(**pack['station_params']))
                        except RuntimeError as exc:
                            self.deb_infeasible_last += 1
                            self.deb_infeasible_total += 1
                            self._log_deb_debug('solve_infeasible_no_t_dep_extension', {'station_id': int(sid), 'current_time': float(t_now), 'reason': str(exc), 'queue_len': int(len(self.station_data[sid]['queue']))})
                            plan = self._build_deb_infeasible_fallback_plan(sid, t_now)
                    self.deb_online_time_sec_last += float(time.perf_counter() - _deb_t0)
                    last_plan[sid] = plan
                else:
                    plan = last_plan[sid]
                    if plan is None:
                        plan = {}
                        last_plan[sid] = plan
                energy_before_execution = {int(vid): float(self.veh[int(vid)]['E']) for vid in self.station_data[sid]['queue'] if int(vid) in self.veh}
                try:
                    executed = self.apply_station_powers(sid, plan, sub, allow_scaling=False, deb_mode=True)
                except Exception as exc:
                    if certificate_holder is not None:
                        self._charging_certificates.pop(int(sid), None)
                    self._certificate_event('execution_failed', sid, t_now, repr(exc))
                    self.certificate_events[-1].update({'attempted_control': {str(vid): [float(value) for value in pair] for (vid, pair) in plan.items()}, 'actual_control': None, 'observed_energy_delta_kwh': {str(vid): float(self.veh[vid]['E'] - energy) for (vid, energy) in energy_before_execution.items()}, 'physical_constraints_ok': False if 'station capacity' in str(exc) else None})
                    raise
                self._shift_station_certificate(sid, t_now + float(self.tcfg.dt_lower_sec), certificate_holder, executed)
                if self.certificate_maintenance_enabled and self.station_admission_enabled and self.use_full_horizon_admission:
                    self._record_certificate_execution(sid, t_now, plan, executed, self._certificate_plan_source.pop(int(sid), 'unknown'))
                self._account_deb_power(sid, executed, hours_lower, energy_by_sid, r_dict, C3)
        return energy_by_sid

    def _run_r4c2_lower_steps(self, r_dict, C3):
        ratio = int(self.tcfg.dt_upper_sec // self.tcfg.dt_lower_sec)
        hours = self.tcfg.dt_lower_sec / 3600.0
        energy = {sid: {'buy_kwh': 0.0, 'sell_kwh': 0.0} for sid in self.station_data}
        for sub in range(ratio):
            now = self.t_sec + sub * self.tcfg.dt_lower_sec
            with admission.LOCK:
                for sid in self.station_data:
                    if self._release_ready_station_vehicles(sid, now, deb_mode=True):
                        self._r4c2_epoch[sid] = self._r4c2_epoch.get(sid, 0) + 1
                self._step_wait_tracker.begin_fine(sub, [vid for (vid, v) in self.veh.items() if v.get('mode') == 'WAITING_FOR_ADMISSION'])
                for (sid, station) in self.station_data.items():
                    if not station['queue']:
                        if self._charging_certificates.pop(sid, None) is not None:
                            self._certificate_event('completed', sid, now)
                        self._record_charging_resource_pressure(sid, {})
                        continue
                    started = time.perf_counter()
                    executed = admission.execute_fine(self, sid, sub, now)
                    elapsed = time.perf_counter() - started
                    self.deb_online_time_sec_last += elapsed
                    self.certificate_online_time_sec += elapsed
                    self.r4c2_metrics.append(dict(phase='fine_apply', station=sid, total_ms=elapsed * 1000))
                    self._account_deb_power(sid, executed, hours, energy, r_dict, C3)
        return energy

    def _process_charging_boundary(self, boundary_t, pending_station_arrivals, flag, rcsc_records_by_vid):
        self._process_unadmitted_waiting(boundary_t)
        for (vid, sid, arrival_energy) in pending_station_arrivals:
            self._resolve_station_arrival(vid, sid, step_end_t=boundary_t, arrival_energy=arrival_energy, deb_flag=bool(flag), rcsc_records_by_vid=rcsc_records_by_vid)

    def step(self, joint_actions: Dict[int, Dict], deb_flag: bool):
        flag = deb_flag
        if self.done_flag:
            self._step_wait_tracker = ChargingWaitTracker(len(self.veh), int(self.tcfg.dt_upper_sec // self.tcfg.dt_lower_sec))
            self._step_wait_tracker.mark_empty_terminal()
            costs = np.zeros(3, dtype=np.float32)
            info = {'t': self.t_sec, 'executed_actions': {}, 'pickup_flags': {}, 'deb_online_time_sec': 0.0, 'avg_order_dist_km': float(self.avg_order_dist_km()) if hasattr(self, 'avg_order_dist_km') else 0.0, 'avg_completed_order_dist_km': float(self.avg_completed_order_dist_km()) if hasattr(self, 'avg_completed_order_dist_km') else 0.0, 'avg_canceled_order_dist_km': float(self.avg_canceled_order_dist_km()) if hasattr(self, 'avg_canceled_order_dist_km') else 0.0, 'costs': costs}
            info.update(self._build_aux_cost_info(0.0, 0.0, 0.0))
            return (info, {}, costs, True)
        self.served_last = 0
        self.delayed_last = 0
        self.delay_time = 0.0
        self.pickup_response_last = 0.0
        self.pickup_response_count_last = 0
        self.charged_last = 0
        self.deplete_last = 0
        self.route_deplete_last = 0
        self.travel_task_last = 0
        self.travel_route_last = 0
        self.route_violation_last = 0
        self.route_unsafe_start_last = 0
        self.route_first_crossing_last = 0
        self.route_energy_completed_last = 0
        self.route_energy_exceed_last = 0
        self.composite_energy_completed_last = 0
        self.composite_energy_exceed_last = 0
        self.rcsc_accepted_route_last = 0
        self.rcsc_accepted_crossing_last = 0
        self.energy_segment_records_last = []
        self.route_energy_records_last = []
        self.composite_energy_records_last = []
        self._depleted_vehicles_this_step = set()
        self.rcsc_decision_records_last = []
        self.rcsc_reroute_records_last = []
        self.admission_diagnostic_records_last = []
        self.rejected_vehicle_events_last = []
        self.physical_deplete_last = 0
        self._physical_depleted_vehicles_this_step = set()
        self.energy_segment_count_last = 0
        self.energy_exceed_count_last = 0
        self.energy_excess_kwh_last = 0.0
        self.energy_max_relative_residual_last = 0.0
        self.energy_overdraw_count_last = 0
        self.energy_overdraw_kwh_last = 0.0
        self._last_order_dist_sum_km = 0.0
        self._last_order_count = 0
        self._last_completed_order_dist_sum_km = 0.0
        self._last_completed_order_count = 0
        self._last_canceled_order_dist_sum_km = 0.0
        self._last_canceled_order_count = 0
        for _v in self.veh.values():
            _v['last_charge_power'] = 0.0
        self.depart_last = 0
        self.depart_ready_last = 0
        self.depart_deficit_last = 0.0
        self.dep_deadline_check_last = 0
        self.dep_ready_deadline_last = 0
        self.dep_deadline_deficit_last = 0.0
        self.dep_delay_sec_last = 0.0
        self.admitted_charging_vehicle_last = 0
        self.admission_attempt_last = 0
        self.admission_rejection_last = 0
        self.admission_reroute_last = 0
        self.admission_no_station_last = 0
        self.deb_admitted_last = 0
        self.deb_target_check_last = 0
        self.deb_target_ready_last = 0
        self.target_departure_check_last = 0
        self.on_time_departure_readiness_last = 0
        self.departure_energy_deficit_at_t_dep_last = 0.0
        self.soc_at_t_dep_sum_last = 0.0
        self.soc_at_t_dep_count_last = 0
        self.charging_cost_last = 0.0
        self.departure_soc_sum_last = 0.0
        self.departure_soc_count_last = 0
        self.over_target_energy_last = 0.0
        self.deb_online_time_sec_last = 0.0
        self.deb_infeasible_last = 0
        self.deb_next_step_violation_last = 0
        self.deb_queued_boundary_violation_last = 0
        self.departure_readiness_failure_last = 0
        self.departure_energy_deficit_last = 0.0
        self.deb_debug_events_last = 0
        self.deb_debug_records_last = []
        self.t_dep_debug_events_last = 0
        self.t_dep_debug_records_last = []
        self._certificate_event_start = len(self.certificate_events)
        self._certificate_time_step_start = self.certificate_online_time_sec
        if not flag or not self.station_admission_enabled or (not self.use_full_horizon_admission) or (not self.certificate_maintenance_enabled):
            for sid in list(self._charging_certificates):
                self._certificate_event('invalidated', sid, self.t_sec, 'certificate_mode_disabled')
            self._charging_certificates.clear()
            for sid in self.station_data:
                self.certificate_guarantee_state[int(sid)] = {'status': 'UNCERTIFIED' if self.station_data[int(sid)]['queue'] else 'EMPTY', 'reason': 'certificate_mode_disabled', 't_sec': float(self.t_sec)}
        self._station_energy_acc_kwh = {sid: 0.0 for sid in self.station_data.keys()}
        self._reset_aux_cost_buffers()
        (C1, C2, C3) = ({}, {}, {})
        r_dict: Dict[int, float] = {}
        pickup_flags = {int(vid): 0.0 for vid in self.get_agents()}
        decision_vehicle_ids: List[int] = []
        for _vid in self.get_agents():
            C1[int(_vid)] = 0.0
            C2[int(_vid)] = 0.0
            C3[int(_vid)] = 0.0
        rcsc_records_by_vid: Dict[int, Dict] = {}
        for vid in self.get_agents():
            v = self.veh[vid]
            a = joint_actions.get(vid, {'type': 'idle'})
            if v['locked']:
                pass
            else:
                if self.require_rcsc_screening:
                    self._assert_rcsc_dispatch(v, a)
                if a.get('_shield_outcome') in RCSC_OUTCOMES:
                    original = a['_shield_original_action']
                    sid = a.get('target') if a.get('type') == 'charge' else None
                    rcsc_record = {'t_sec': float(self.t_sec), 'vehicle_id': int(vid), 'sampled_slot': a.get('_slot_idx'), 'original_action': json.dumps(original, sort_keys=True), 'transformed_action': json.dumps(self._rcsc_action_identity(a), sort_keys=True), 'final_executed_action': json.dumps(self._rcsc_action_identity(a), sort_keys=True), 'outcome': a['_shield_outcome'], 'execution_status': 'selected', 'fallback_candidate_slot': a.get('_shield_fallback_candidate_slot'), 'shield_reason': a.get('_shield_reason', ''), 'start_energy_kwh': float(v['E']), 'E_min_kwh': float(v['E_min']), 'basic_margin_kwh': a.get('_shield_basic_margin_kwh'), 'reserved_margin_kwh': a.get('_shield_reserved_margin_kwh'), 'emergency_margin_kwh': a.get('_shield_emergency_margin_kwh'), 'critical_energy_kwh': a.get('_shield_critical_energy_kwh'), 'projected_admission': a.get('_shield_projected_admission'), 'low_energy_emergency_stop': bool(a.get('_shield_low_energy_stop', False)), 'end_energy_kwh': None, 'idle_aux_kwh': None, 'below_minimum_after_idle': None, 'physically_depleted_after_idle': None, 'operational_reserve_kwh': a.get('_shield_operational_reserve_kwh'), 'capacity_proxy': a.get('_shield_capacity_proxy'), 'station_queue_len': len(self.station_data[int(sid)]['queue']) if sid is not None else None, 'planned_recovery_sid': a.get('_shield_recovery_sid')}
                    self.rcsc_decision_records_last.append(rcsc_record)
                    rcsc_records_by_vid[int(vid)] = rcsc_record
                decision_vehicle_ids.append(int(vid))
                v['route_audit'] = None
                if a.get('_shield_outcome') == 'fallback_idle':
                    v['low_energy_emergency_stop'] = True
                elif a.get('type') in ('order', 'reloc', 'charge'):
                    v['low_energy_emergency_stop'] = False
                self._record_depletion_if_needed(int(vid))
                self._record_physical_depletion_if_needed(int(vid))
                if a['type'] == 'order':
                    order = self._take_order(a.get('order_id'))
                    if order is None:
                        if int(vid) in rcsc_records_by_vid:
                            rcsc_records_by_vid[int(vid)]['execution_status'] = 'order_unavailable'
                            rcsc_records_by_vid[int(vid)]['final_executed_action'] = '{"type": "idle"}'
                        v['mode'] = 'idle'
                        v['target'] = None
                        v['job'] = None
                        v['move_dst_node'] = None
                        v['move_remain_km'] = 0.0
                        v['locked'] = False
                    else:
                        pickup_unavailable = self.dcfg.pickup_wait_limit_sec is not None and (not self._pickup_window_feasible(v['node'], order))
                        if float(v['E']) < float(v['E_min']) - 1e-07 or pickup_unavailable:
                            if int(vid) in rcsc_records_by_vid:
                                rcsc_records_by_vid[int(vid)]['execution_status'] = 'pickup_deadline_unreachable' if pickup_unavailable else 'below_minimum_energy'
                                rcsc_records_by_vid[int(vid)]['final_executed_action'] = '{"type": "idle"}'
                            self._return_order(order)
                            v['mode'] = 'idle'
                            v['target'] = None
                            v['job'] = None
                            v['move_dst_node'] = None
                            v['move_remain_km'] = 0.0
                            v['locked'] = False
                        else:
                            if int(vid) in rcsc_records_by_vid:
                                rcsc_records_by_vid[int(vid)]['execution_status'] = 'travel_started'
                            self._start_route_audit(v, a, order=order)
                            v['job'] = order
                            v['deadline'] = order['pickup_deadline']
                            v['mode'] = 'to_pickup'
                            v['target'] = order['pickup_node']
                            self._start_trip(v, order['pickup_node'])
                            v['locked'] = True
                elif a['type'] == 'reloc':
                    if int(vid) in rcsc_records_by_vid:
                        rcsc_records_by_vid[int(vid)]['execution_status'] = 'travel_started'
                    self._start_route_audit(v, a)
                    v['mode'] = 'reloc'
                    v['target'] = a['target']
                    v['job'] = None
                    v['deadline'] = None
                    self._start_trip(v, a['target'])
                    v['locked'] = True
                elif a['type'] == 'charge':
                    if int(vid) in rcsc_records_by_vid:
                        rcsc_records_by_vid[int(vid)]['execution_status'] = 'travel_started'
                    self._start_route_audit(v, a)
                    sid = a['target'] if not isinstance(a.get('target'), tuple) else a['target'][1]
                    v['mode'] = 'to_station'
                    v['target'] = ('station', sid)
                    v['job'] = None
                    v['deadline'] = None
                    self._start_trip(v, self.station_data[sid]['node'])
                    v['locked'] = True
                else:
                    if int(vid) in rcsc_records_by_vid:
                        rcsc_records_by_vid[int(vid)]['execution_status'] = 'non_travel'
                    v['mode'] = 'idle'
                    v['target'] = None
                    v['move_dst_node'] = None
                    v['move_remain_km'] = 0.0
                    v['locked'] = False
        pending_station_arrivals: List[Tuple[int, int, float]] = []
        for (vid, v) in self.veh.items():
            r_dict[vid] = 0.0
            C1.setdefault(vid, 0.0)
            C2.setdefault(vid, 0.0)
            C3.setdefault(vid, 0.0)
            if v['mode'] in ('to_pickup', 'serving', 'reloc', 'to_station'):
                mode_before_move = str(v.get('mode', ''))
                event = (mode_before_move, int(v['node']), v['move_dst_node'], float(v.get('move_remain_km', 0.0)).hex(), float(v.get('move_remain_sec', 0.0)).hex())
                (arrived, moved) = self._advance_trip(v, self.tcfg.dt_upper_sec)
                moved = max(0.0, float(moved))
                if moved > 1e-09:
                    self.travel_task_last += 1
                self._step_total_distance = float(getattr(self, '_step_total_distance', 0.0)) + moved
                if mode_before_move in ('reloc', 'to_station'):
                    self._step_non_revenue_distance = float(getattr(self, '_step_non_revenue_distance', 0.0)) + moved
                true_rate = self.fcfg.kwh_per_km if self.fcfg.true_kwh_per_km is None else float(self.fcfg.true_kwh_per_km)
                e_rate = true_rate * self._sample_energy_noise_multiplier(vid, event)
                e_consume = max(0.0, moved * e_rate)
                predicted = 0.0
                if moved > 1e-09:
                    predicted = moved * self.fcfg.kwh_per_km * (self.fcfg.energy_upper_multiplier if self.fcfg.energy_upper_multiplier is not None else 1.0 + self._z_of_quantile(self.fcfg.energy_quantile_level) * self.fcfg.energy_predictor_sigma)
                    self.energy_segment_count_last += 1
                    excess = max(0.0, e_consume - predicted)
                    if excess > 1e-09:
                        self.energy_exceed_count_last += 1
                        self.energy_excess_kwh_last += excess
                    relative = e_consume / max(1e-09, moved * self.fcfg.kwh_per_km) - 1.0
                    self.energy_max_relative_residual_last = max(self.energy_max_relative_residual_last, relative)
                E_before = float(v['E'])
                overdraw = max(0.0, e_consume - E_before)
                if overdraw > 1e-09:
                    self.energy_overdraw_count_last += 1
                    self.energy_overdraw_kwh_last += overdraw
                v['E'] = max(0.0, E_before - e_consume)
                if moved > 1e-09:
                    self._record_route_movement(v, E_before, moved, e_consume, predicted, mode_before_move)
                if moved > 1e-09 and float(v['E']) < float(v['E_min']) - 1e-07:
                    self.route_deplete_last += 1
                self._record_depletion_if_needed(int(vid))
                self._record_physical_depletion_if_needed(int(vid))
                self._energy_acc['drive_kwh'] += E_before - float(v['E'])
                r_dict[vid] -= self.fcfg.cost_per_km * moved
                step_end_t = float(self.t_sec + self.tcfg.dt_upper_sec)
                if arrived:
                    if v['mode'] == 'to_pickup':
                        pickup_t = step_end_t
                        o = v['job']
                        ddl = float(o['pickup_deadline'])
                        ddl_passed = self._effective_pickup_deadline(o)
                        pickup_flags[int(vid)] = 1.0
                        if pickup_t > ddl_passed:
                            self._cancel_active_order(v, count_sla_violation=True)
                        else:
                            self._record_picked_order(o, pickup_t)
                            v['last_pickup_response_sec'] = float(o.get('pickup_response_sec', 0.0))
                            v['mode'] = 'serving'
                            v['target'] = o['drop_node']
                            self._start_trip(v, o['drop_node'])
                            if pickup_t > ddl:
                                lateness = pickup_t - ddl
                                C2[vid] = lateness
                                self.delay_time += lateness
                                self.delayed_last += 1
                            v['locked'] = True
                    elif v['mode'] == 'serving':
                        o = v['job']
                        dist_trip = self._dist_nodes(o['pickup_node'], o['drop_node'])
                        o['t_complete'] = self.t_sec
                        o['lead_total'] = (o['t_complete'] - o['t_create']) / 60.0
                        if 't_pickup' in o:
                            o['wait_to_pick'] = (float(o['t_pickup']) - float(o['t_create'])) / 60.0
                        elif 't_assign' in o:
                            o['wait_to_pick'] = (float(o['t_assign']) - float(o['t_create'])) / 60.0
                        else:
                            o['wait_to_pick'] = o['lead_total']
                        o['in_vehicle'] = (o['t_complete'] - o['t_assign']) / 60.0 if 't_assign' in o else 0.0
                        self.lead_hist.append(o['lead_total'])
                        self.wait_hist.append(o['wait_to_pick'])
                        self.inveh_hist.append(o['in_vehicle'])
                        v['mode'] = 'idle'
                        v['job'] = None
                        v['target'] = None
                        v['deadline'] = None
                        self._complete_order(o['id'])
                        v['locked'] = False
                        self._end_route_audit(v, 'completed')
                        self.served_last += 1
                        r_dict[vid] += dist_trip * self.dcfg.reward_per_km
                    elif v['mode'] == 'reloc':
                        v['mode'] = 'idle'
                        v['target'] = None
                        v['locked'] = False
                        self._end_route_audit(v, 'completed')
                    elif v['mode'] == 'to_station':
                        sid = int(v['target'][1])
                        pending_station_arrivals.append((int(vid), sid, float(v['E'])))
                elif v['mode'] == 'to_pickup':
                    o = v.get('job')
                    if o is not None:
                        ddl = float(o['pickup_deadline'])
                        ddl_passed = self._effective_pickup_deadline(o)
                        deadline_missed = step_end_t >= ddl_passed if self.dcfg.pickup_wait_limit_sec is not None else step_end_t > ddl_passed
                        if deadline_missed:
                            pickup_flags[int(vid)] = 1.0
                            self._cancel_active_order(v, count_sla_violation=True)
            elif v['mode'] == 'at_station':
                pass
            else:
                idle_consume = self.fcfg.aux_kwh_per_h * (self.tcfg.dt_upper_sec / 3600.0)
                E_before = float(v['E'])
                v['E'] = max(0.0, E_before - idle_consume)
                self._record_depletion_if_needed(int(vid))
                self._record_physical_depletion_if_needed(int(vid))
                self._energy_acc['idle_kwh'] += E_before - float(v['E'])
        if flag:
            energy_by_sid = self._run_deb_lower_steps(r_dict, C3)
        else:
            r_ratio = int(self.tcfg.dt_upper_sec // self.tcfg.dt_lower_sec)
            hours_lower = self.tcfg.dt_lower_sec / 3600.0
            energy_by_sid = {sid: {'buy_kwh': 0.0, 'sell_kwh': 0.0} for sid in self.station_data.keys()}
            for sub in range(r_ratio):
                t_now = self.t_sec + sub * self.tcfg.dt_lower_sec
                self._step_wait_tracker.begin_fine(sub, [vid for (vid, v) in self.veh.items() if v.get('mode') == 'WAITING_FOR_ADMISSION'])
                stations = self.station_snapshot(t_now_override=t_now)
                for sid in self.station_data.keys():
                    if len(self.station_data[sid]['queue']) == 0:
                        self._record_charging_resource_pressure(sid, {})
                        continue
                    pack = stations[sid]
                    charging_plan = self._build_fixed_no_deb_charging_plan(sid, pack['vehicles'])
                    executed = self.apply_station_powers(sid, charging_plan, sub, allow_scaling=False)
                    sum_Pc_exec = 0.0
                    sum_Pd_exec = 0.0
                    for (vid, (Pc, Pd)) in executed.items():
                        v = self.veh.get(int(vid), None)
                        if v is None:
                            continue
                        self.veh[vid]['last_charge_power'] = float(Pc)
                        sum_Pc_exec += float(Pc)
                        sum_Pd_exec += float(Pd)
                        charge_cost = float(Pc) * hours_lower * float(self.scfg.price_buy)
                        r_dict[vid] -= charge_cost
                        self.charging_cost_last += float(charge_cost)
                        self.charging_cost_total += float(charge_cost)
                        C3[vid] += float(Pc)
                    self._record_charging_resource_pressure(sid, executed)
                    self._station_energy_acc_kwh[sid] += float(sum_Pc_exec) * hours_lower
                    energy_by_sid[sid]['buy_kwh'] += sum_Pc_exec * hours_lower
                    energy_by_sid[sid]['sell_kwh'] += sum_Pd_exec * hours_lower
        boundary_t = float(self.t_sec + self.tcfg.dt_upper_sec)
        self._process_charging_boundary(boundary_t, pending_station_arrivals, flag, rcsc_records_by_vid)
        station_energy_summary = [energy_by_sid[sid] for sid in sorted(energy_by_sid.keys())]
        energy = self.pop_energy_stats()
        self._dedupe_queues()
        if self.t_sec + self.tcfg.dt_upper_sec >= self.max_time:
            for vehicle in self.veh.values():
                self._end_route_audit(vehicle, 'censored_episode_end')
        self.t_sec = self.t_sec + self.tcfg.dt_upper_sec
        if self.t_sec >= self.max_time:
            self.done_flag = True
        self._expire_pending()
        c_true = self.compute_costs(costs_dict={'C1': C1, 'C2': C2, 'C3': C3}, pickup_flags=pickup_flags, decision_vehicle_ids=decision_vehicle_ids)
        self._generate_orders(self.tcfg.dt_upper_sec)
        for record in self.rcsc_decision_records_last:
            if record['outcome'] == 'fallback_idle':
                vehicle = self.veh[int(record['vehicle_id'])]
                record['end_energy_kwh'] = float(vehicle['E'])
                record['idle_aux_kwh'] = max(0.0, float(record['start_energy_kwh']) - float(vehicle['E']))
                record['below_minimum_after_idle'] = float(vehicle['E']) < float(vehicle['E_min'])
                record['physically_depleted_after_idle'] = float(vehicle['E']) <= 1e-07
        locked_count = sum((1 for v in self.veh.values() if v['locked']))
        info = {'t': self.t_sec, 'pickup_flags': pickup_flags, 'locked_count': locked_count, 'station_energy_summary': station_energy_summary, 'energy': energy, 'energy_prediction_audit': {'segments': int(self.energy_segment_count_last), 'exceedances': int(self.energy_exceed_count_last), 'excess_kwh': float(self.energy_excess_kwh_last), 'max_relative_residual': float(self.energy_max_relative_residual_last), 'overdraw_segments': int(self.energy_overdraw_count_last), 'overdraw_kwh': float(self.energy_overdraw_kwh_last), 'completed_routes': int(self.route_energy_completed_last), 'route_exceedances': int(self.route_energy_exceed_last), 'observed_composites': int(self.composite_energy_completed_last), 'composite_exceedances': int(self.composite_energy_exceed_last), 'rcsc_accepted_routes': int(self.rcsc_accepted_route_last), 'rcsc_accepted_first_crossings': int(self.rcsc_accepted_crossing_last)}, 'energy_segment_records': self.energy_segment_records_last, 'route_energy_records': self.route_energy_records_last, 'composite_energy_records': self.composite_energy_records_last, 'rcsc_decision_records': self.rcsc_decision_records_last, 'rcsc_reroute_records': self.rcsc_reroute_records_last, 'decision_vehicle_count': int(len(decision_vehicle_ids)), 'deb_online_time_sec': float(getattr(self, 'deb_online_time_sec_last', 0.0)), 'certificate_online_time_sec': float(self.certificate_online_time_sec - self._certificate_time_step_start), 'certificate_counts_total': dict(self.certificate_counts), 'certificate_active_stations': sorted(self._charging_certificates), 'certificate_guarantee_state': copy.deepcopy(self.certificate_guarantee_state), 'certificate_events': self.certificate_events[self._certificate_event_start:], 'candidate_admission_flag': bool(self.station_admission_enabled), 'arrival_admission_flag': bool(self.station_admission_enabled), 'no_deb_power_ratio': float(getattr(self.scfg, 'no_deb_power_ratio', 0.8)), 'no_deb_per_port_power_avg': float(np.mean([self._fixed_no_deb_per_port_power(int(sid)) for sid in self.station_data.keys()])) if self.station_data else 0.0, 'deb_proactive_to_target': bool(getattr(self.scfg, 'deb_proactive_to_target', True)), 'deb_extra_buffer_kappa': float(getattr(self.scfg, 'deb_extra_buffer_kappa', 0.2)), 'deb_infeasible_count': int(getattr(self, 'deb_infeasible_last', 0)), 'deb_next_step_violation_count': int(getattr(self, 'deb_next_step_violation_last', 0)), 'deb_queued_boundary_violation_count': int(getattr(self, 'deb_queued_boundary_violation_last', 0)), 'departure_readiness_failure_count': int(getattr(self, 'departure_readiness_failure_last', 0)), 'departure_energy_deficit': float(getattr(self, 'departure_energy_deficit_last', 0.0)), 'deb_debug_events': int(getattr(self, 'deb_debug_events_last', 0)), 't_dep_debug_events': int(getattr(self, 't_dep_debug_events_last', 0)), 'admitted_charging_vehicle_count': int(getattr(self, 'admitted_charging_vehicle_last', 0)), 'admission_attempt_count': int(getattr(self, 'admission_attempt_last', 0)), 'admission_rejection_count': int(getattr(self, 'admission_rejection_last', 0)), 'admission_reroute_count': int(getattr(self, 'admission_reroute_last', 0)), 'admission_no_station_count': int(getattr(self, 'admission_no_station_last', 0)), 'rejected_vehicle_events': list(self.rejected_vehicle_events_last), 'waiting_for_admission_count': sum((v['mode'] == 'WAITING_FOR_ADMISSION' for v in self.veh.values())), 'unserviceable_count': sum((v['mode'] == 'UNSERVICEABLE' for v in self.veh.values())), 'deb_admitted_count': int(getattr(self, 'deb_admitted_last', 0)), 'deb_target_check_count': int(getattr(self, 'deb_target_check_last', 0)), 'deb_target_ready_count': int(getattr(self, 'deb_target_ready_last', 0)), 'target_departure_check_count': int(getattr(self, 'target_departure_check_last', 0)), 'on_time_departure_readiness_count': int(getattr(self, 'on_time_departure_readiness_last', 0)), 'OT_DRR_target_based': float(getattr(self, 'on_time_departure_readiness_last', 0) / max(1, int(getattr(self, 'target_departure_check_last', 0)))), 'depart_count': int(getattr(self, 'depart_last', 0)), 'depart_ready_count': int(getattr(self, 'depart_ready_last', 0)), 'DRR': float(getattr(self, 'depart_ready_last', 0) / max(1, int(getattr(self, 'depart_last', 0)))), 'departure_energy_deficit_at_t_dep': float(getattr(self, 'departure_energy_deficit_at_t_dep_last', 0.0)), 'soc_at_t_dep_sum': float(getattr(self, 'soc_at_t_dep_sum_last', 0.0)), 'soc_at_t_dep_count': int(getattr(self, 'soc_at_t_dep_count_last', 0)), 'charging_cost': float(getattr(self, 'charging_cost_last', 0.0)), 'departure_soc_sum': float(getattr(self, 'departure_soc_sum_last', 0.0)), 'departure_soc_count': int(getattr(self, 'departure_soc_count_last', 0)), 'over_target_energy_kwh': float(getattr(self, 'over_target_energy_last', 0.0)), 'order_dist_sum_km_step': float(getattr(self, '_last_order_dist_sum_km', 0.0)), 'order_count_step': int(getattr(self, '_last_order_count', 0)), 'completed_order_dist_sum_km_step': float(getattr(self, '_last_completed_order_dist_sum_km', 0.0)), 'completed_order_count_step': int(getattr(self, '_last_completed_order_count', 0)), 'canceled_order_dist_sum_km_step': float(getattr(self, '_last_canceled_order_dist_sum_km', 0.0)), 'canceled_order_count_step': int(getattr(self, '_last_canceled_order_count', 0)), 'order_dist_sum_km': float(getattr(self, '_ep_order_dist_sum_km', 0.0)), 'order_count': int(getattr(self, '_ep_order_count', 0)), 'completed_order_dist_sum_km': float(getattr(self, '_ep_completed_order_dist_sum_km', 0.0)), 'completed_order_count': int(getattr(self, '_ep_completed_order_count', 0)), 'canceled_order_dist_sum_km': float(getattr(self, '_ep_canceled_order_dist_sum_km', 0.0)), 'canceled_order_count': int(getattr(self, '_ep_canceled_order_count', 0)), 'avg_order_dist_km': float(self.avg_order_dist_km()), 'avg_completed_order_dist_km': float(self.avg_completed_order_dist_km()), 'avg_canceled_order_dist_km': float(self.avg_canceled_order_dist_km()), 'costs': c_true}
        info.update(getattr(self, '_last_aux_cost_info', {}))
        if self.record_admission_diagnostics:
            info['admission_diagnostic_records'] = self.admission_diagnostic_records_last
        return (info, r_dict, c_true, self.done_flag)

    def compute_costs(self, costs_dict: Dict[str, Dict[int, float]], pickup_flags: Dict[int, float] | None=None, decision_vehicle_ids: Optional[List[int]]=None) -> np.ndarray:
        """Compute operation-oriented auxiliary costs for training.

        RCSC/DEB provide runtime energy safety and charging feasibility. These
        three costs are training-side operational signals with the same vector
        shape expected by MAPPO/Lagrangian.
        """
        c1_true = self._compute_c1_non_revenue_mileage()
        c2_true = self._compute_c2_service_response()
        c3_true = self._step_wait_tracker.summary()['total']
        costs = np.array([max(0.0, float(c1_true)), max(0.0, float(c2_true)), max(0.0, float(c3_true))], dtype=np.float32)
        self._last_aux_cost_info = self._build_aux_cost_info(float(costs[0]), float(costs[1]), float(costs[2]))
        return costs

    def _deb_debug_enabled(self) -> bool:
        return bool(getattr(self, 'debug_deb', False))

    def _log_deb_debug(self, event: str, fields: Optional[Dict[str, Any]]=None) -> None:
        fields = dict(fields or {})
        fields['event'] = str(event)
        self.deb_debug_events_last = int(getattr(self, 'deb_debug_events_last', 0)) + 1
        self.deb_debug_events_total = int(getattr(self, 'deb_debug_events_total', 0)) + 1
        if len(getattr(self, 'deb_debug_records_last', [])) < 200:
            self.deb_debug_records_last.append(fields)
        if self._deb_debug_enabled():
            print('[DEB DEBUG]', fields)

    def _deb_effective_power(self, v: Dict[str, Any], station_id: Optional[int]=None) -> Dict[str, float]:
        """Conservative station-sharing power used only by with-DEB boundaries."""
        sid = station_id
        if sid is None:
            sid = v.get('station_sid', None)
        P_station = float(self.scfg.P_cs_max)
        if sid is not None and int(sid) in self.station_data:
            P_station = float(self.station_data[int(sid)].get('P_cs_max', self.scfg.P_cs_max))
        q_f = max(1, int(getattr(self.scfg, 'ports_per_station', 1)))
        P_max = max(0.0, float(v.get('P_c_max', self.scfg.P_c_max) or self.scfg.P_c_max))
        P_max = min(P_max, float(self.scfg.P_c_max))
        chi = float(getattr(self.scfg, 'deb_power_chi', 0.8))
        P_eff = min(P_max, chi * P_station / float(q_f))
        return {'P_max': float(P_max), 'P_eff': float(max(1e-09, P_eff)), 'deb_power_chi': float(chi), 'station_transformer_capacity': float(P_station), 'station_num_ports': int(q_f)}

    def _deb_next_step_requirement(self, v: Dict[str, Any], t_start: float, station_id: Optional[int]=None) -> Dict[str, float]:
        """Return strict next-step DEB quantities for one admitted vehicle.

        Energies are kWh, powers are kW, and times are seconds. The lower bound
        is evaluated at ``t_start + dt_lower_sec`` and uses a conservative
        station-sharing P_eff. P_max remains only the physical allocation cap.
        """
        dt_sec = float(self.tcfg.dt_lower_sec)
        t_next = float(t_start) + dt_sec
        B = float(v['B'])
        E_now = float(v['E'])
        E_tar = float(v.get('E_tar', min(B, max(E_now, float(self.scfg.target_soc) * B))))
        T_dep = float(v.get('T_dep', t_next))
        E_min = float(self._station_charge_binding(v)['E_min']) if self.adaptive_deb_enabled else float(v.get('E_min', self.fcfg.E_min_soc * B))
        eta_c = max(1e-09, float(self.scfg.eta_c))
        peff_info = self._deb_effective_power(v, station_id=station_id)
        P_max = float(peff_info['P_max'])
        P_eff = float(peff_info['P_eff'])
        remaining_h_after_next = max(0.0, (T_dep - t_next) / 3600.0)
        E_min_next = E_tar - eta_c * max(1e-09, P_eff) * remaining_h_after_next
        E_min_next = max(E_min, E_min_next)
        if t_next >= T_dep - 1e-09:
            E_min_next = max(E_min_next, E_tar)
        E_min_next = min(max(E_min_next, 0.0), B)
        remaining_h_now = max(0.0, (T_dep - float(t_start)) / 3600.0)
        E_min_now = E_tar - eta_c * max(1e-09, P_eff) * remaining_h_now
        E_min_now = min(max(max(E_min, E_min_now), 0.0), B)
        denom = max(1e-09, eta_c * dt_sec / 3600.0)
        P_req = max(0.0, (E_min_next - E_now) / denom)
        E_max_next = min(0.9 * B, max(E_tar, E_min_next, E_now))
        E_max_next = min(max(E_max_next, E_min_next), B)
        return {'E_min_now': float(E_min_now), 'E_min_next': float(E_min_next), 'E_max_next': float(E_max_next), 'P_req': float(P_req), 'P_max': float(P_max), 'P_eff': float(P_eff), 'deb_power_chi': float(peff_info['deb_power_chi']), 'station_transformer_capacity': float(peff_info['station_transformer_capacity']), 'station_num_ports': int(peff_info['station_num_ports']), 'T_dep': float(T_dep), 'E_tar': float(E_tar), 'remaining_time_sec': float(max(0.0, T_dep - float(t_start))), 'dt_sec': float(dt_sec)}

    def _record_target_departure_deadline_if_due(self, vid: int, t_now: float, *, controller: str='', force_ready_if_early_departure: bool=False) -> None:
        """Record T_dep target-readiness failure once per station session."""
        if int(vid) not in self.veh:
            return
        v = self.veh[int(vid)]
        if bool(v.get('target_departure_checked', v.get('deb_control_deadline_checked', False))):
            return
        T_dep = v.get('T_dep', None)
        E_tar = v.get('E_tar', None)
        if T_dep is None or E_tar is None:
            return
        if force_ready_if_early_departure and float(t_now) <= float(T_dep) + 1e-09:
            E_now = float(v['E'])
            deficit = 0.0
            ready = True
        elif float(t_now) >= float(T_dep) - 1e-09:
            E_now = float(v['E'])
            deficit = max(0.0, float(E_tar) - E_now)
            ready = charging_departure_ready(E_now, E_tar)
        else:
            return
        self.target_departure_check_last += 1
        self.target_departure_check_total += 1
        if v.get('deb_admitted_session', False):
            self.deb_target_check_last += 1
            self.deb_target_check_total += 1
            if ready:
                self.deb_target_ready_last += 1
                self.deb_target_ready_total += 1
        soc_at_t_dep = E_now / max(1e-09, float(v.get('B', 1.0)))
        self.soc_at_t_dep_sum_last += float(soc_at_t_dep)
        self.soc_at_t_dep_sum_total += float(soc_at_t_dep)
        self.soc_at_t_dep_count_last += 1
        self.soc_at_t_dep_count_total += 1
        if ready:
            self.on_time_departure_readiness_last += 1
            self.on_time_departure_readiness_total += 1
        self.departure_energy_deficit_at_t_dep_last += float(deficit)
        self.departure_energy_deficit_at_t_dep_total += float(deficit)
        if not ready:
            self.departure_readiness_failure_last += 1
            self.departure_readiness_failure_total += 1
            self.departure_energy_deficit_last += float(deficit)
            self.departure_energy_deficit_total += float(deficit)
            self._log_deb_debug('departure_readiness_failure', {'controller': str(controller), 'vehicle_id': int(vid), 'station_id': v.get('station_sid', None), 'current_time': float(t_now), 'E_now': E_now, 'E_target': float(E_tar), 'T_dep': float(T_dep), 'departure_deficit': float(deficit)})
            if self._t_dep_debug_enabled():
                self._log_t_dep_debug({'event': 'departure_readiness_failure', 'controller': str(controller), 'vehicle_id': int(vid), 'station_id': v.get('station_sid', None), 'T_arr': float(v.get('station_enter_t', 0.0) or 0.0), 'T_dep_aligned': float(T_dep), 'E_current': E_now, 'E_tar': float(E_tar), 'departure_energy_deficit': float(deficit), 'departure_delay': 0.0})
        v['target_departure_checked'] = True
        v['deb_control_deadline_checked'] = True

    def _record_deb_control_deadline_if_due(self, vid: int, t_now: float) -> None:
        """Backward-compatible wrapper for target departure readiness checks."""
        self._record_target_departure_deadline_if_due(int(vid), float(t_now), controller='DEB')

    def station_snapshot(self, *, t_now_override: float | None=None) -> Dict[int, Dict]:
        """
        站侧快照：显式导出 lower-layer LP 的外生输入。

        与上一版不同，这里不再根据站点瞬时负载经验性重算 E_tar/T_dep；
        它们在车辆入站时一次性确定，并在当前充电会话中保持稳定。
        """
        self._dedupe_queues()
        snap: Dict[int, Dict] = {}
        t_now = float(self.t_sec if t_now_override is None else t_now_override)
        for (sid, sd) in self.station_data.items():
            queue = list(sd['queue'])
            arrived_queue = []
            for vid in queue:
                if int(vid) not in self.veh:
                    continue
                enter_t = self.veh[int(vid)].get('station_enter_t', None)
                if enter_t is not None and float(enter_t) > t_now + 1e-09:
                    continue
                arrived_queue.append(int(vid))
            serviceable = arrived_queue[:max(0, int(self.scfg.ports_per_station))]
            vehicles = []
            for (qpos, vid) in enumerate(arrived_queue):
                v = self.veh[vid]
                if v.get('E_tar') is None or v.get('T_dep') is None or v.get('station_sid') != int(sid):
                    self._assign_station_contract(vid, sid, qpos, t_now=t_now)
                vehicles.append({'id': vid, 'queue_pos': int(qpos), 'is_serviceable': bool(vid in serviceable), 'E': float(v['E']), 'E_min': float(v['E_min']), 'T_dep': float(v['T_dep']), 'E_tar': float(v['E_tar']), 'batt': {'B': float(v['B']), 's_min': float(self.fcfg.E_min_soc), 's_max': 0.9, 'eta_c': float(self.scfg.eta_c), 'P_c_max': float(self.scfg.P_c_max)}, 't_now': t_now})
                if self.adaptive_deb_enabled:
                    vehicles[-1].update(self._station_charge_binding(v))
            snap[sid] = {'vehicles': vehicles, 'queue_order': arrived_queue, 'serviceable_vehicle_ids': serviceable, 'station_params': {'P_cs_max': float(self.station_data[sid]['P_cs_max']), 'price_buy': float(self.scfg.price_buy), 'price_sell': float(self.scfg.price_sell), 'n_ports': int(self.scfg.ports_per_station), 'queue_len': int(len(arrived_queue)), 'n_serviceable': int(len(serviceable))}}
        return snap

    def _record_departure_deadline_if_due(self, vid: int, t_now: float, force_ready_if_early_departure: bool=False) -> None:
        """Record scheduled departure readiness exactly once for a station session.

        Strict actual departure makes actual DRR almost always 100%, because a
        vehicle is not released before E >= E_tar.  To make DEB / No-DEB
        comparisons meaningful, this helper records readiness against the
        nominal scheduled departure time T_dep_sched.

        Cases handled:
        1) If a vehicle is still in station at or after T_dep_sched, record
           whether its current E has reached E_tar.
        2) If a vehicle reaches E_tar and leaves before T_dep_sched, count it as
           on-time ready with zero deficit.  Without this case, OT-DRR can stay
           at zero simply because all ready vehicles depart before the scheduled
           check time.
        """
        if vid not in self.veh:
            return
        v = self.veh[int(vid)]
        if bool(v.get('dep_deadline_checked', False)):
            return
        T_sched = v.get('T_dep_sched', None)
        E_tar = v.get('E_tar', None)
        if T_sched is None or E_tar is None:
            return
        T_sched = float(T_sched)
        E_tar = float(E_tar)
        t_now = float(t_now)
        if force_ready_if_early_departure and t_now <= T_sched + 1e-09:
            deficit = 0.0
            ready = True
        elif t_now >= T_sched - 1e-09:
            E_now = float(v['E'])
            deficit = max(0.0, E_tar - E_now)
            ready = charging_departure_ready(E_now, E_tar)
        else:
            return
        self.dep_deadline_check_last += 1
        self.dep_deadline_check_total += 1
        if ready:
            self.dep_ready_deadline_last += 1
            self.dep_ready_deadline_total += 1
        self.dep_deadline_deficit_last += float(deficit)
        self.dep_deadline_deficit_total += float(deficit)
        v['dep_deadline_checked'] = True

    def _audit_waiting_deb_boundaries(self, station_id: int, queue: List[int], active_vids: List[int], t_start: float) -> None:
        active = {int(vid) for vid in active_vids}
        for vid in queue:
            vid = int(vid)
            if vid in active or vid not in self.veh:
                continue
            v = self.veh[vid]
            enter_t = v.get('station_enter_t')
            if enter_t is not None and float(enter_t) > float(t_start) + 1e-09:
                continue
            if v.get('T_dep') is None or v.get('E_tar') is None:
                continue
            req = self._deb_next_step_requirement(v, float(t_start), station_id=station_id)
            deficit = float(req['E_min_next']) - float(v['E'])
            if deficit > 1e-06:
                self.deb_queued_boundary_violation_last += 1
                self.deb_queued_boundary_violation_total += 1
                self.deb_next_step_violation_last += 1
                self.deb_next_step_violation_total += 1
                fields = {'vehicle_id': vid, 'station_id': int(station_id), 'current_time': float(t_start), 'E_now': float(v['E']), 'E_min_next': float(req['E_min_next']), 'T_dep': float(req['T_dep']), 'deficit_kwh': deficit}
                self._log_deb_debug('queued_next_step_boundary_violation', fields)
                if self._deb_debug_enabled():
                    raise RuntimeError('DEB queued next-step boundary violation: ' + str(fields))

    def _release_ready_station_vehicles(self, station_id: int, t_now: float, *, deb_mode: bool, eligible_ids: List[int] | None=None) -> List[int]:
        queue = self.station_data[station_id]['queue']
        candidates = list(queue) if eligible_ids is None else list(eligible_ids)
        released: List[int] = []
        for vid in candidates:
            if vid not in self.veh or vid not in queue:
                continue
            v = self.veh[vid]
            enter_t = v.get('station_enter_t', None)
            if enter_t is not None and float(enter_t) > float(t_now) + 1e-09:
                continue
            E_tar = v.get('E_tar', None)
            if E_tar is None or not charging_departure_ready(v['E'], E_tar):
                continue
            T_dep = v.get('T_dep', None)
            self._record_departure_deadline_if_due(int(vid), float(t_now), force_ready_if_early_departure=True)
            self._record_target_departure_deadline_if_due(int(vid), float(t_now), controller='DEB' if deb_mode else 'no-DEB', force_ready_if_early_departure=True)
            E_out = float(v['E'])
            E_tar_val = float(E_tar)
            deficit = max(0.0, E_tar_val - E_out)
            departure_soc = E_out / max(1e-09, float(v['B']))
            over_target = max(0.0, E_out - E_tar_val)
            self.depart_last += 1
            self.depart_total += 1
            if charging_departure_ready(E_out, E_tar_val):
                self.depart_ready_last += 1
                self.depart_ready_total += 1
            self.depart_deficit_last += float(deficit)
            self.depart_deficit_total += float(deficit)
            self.departure_soc_sum_last += float(departure_soc)
            self.departure_soc_sum_total += float(departure_soc)
            self.departure_soc_count_last += 1
            self.departure_soc_count_total += 1
            self.over_target_energy_last += float(over_target)
            self.over_target_energy_total += float(over_target)
            if T_dep is not None:
                dep_delay = max(0.0, float(t_now) - float(T_dep))
                self.dep_delay_sec_last += float(dep_delay)
                self.dep_delay_sec_total += float(dep_delay)
                if dep_delay > 1e-09 and self._t_dep_debug_enabled():
                    self._log_t_dep_debug({'event': 'actual_departure_delay', 'vehicle_id': int(vid), 'station_id': int(station_id), 'T_arr': float(v.get('station_enter_t', 0.0) or 0.0), 'T_dep_aligned': float(T_dep), 'actual_departure_time': float(t_now), 'E_current': E_out, 'E_tar': E_tar_val, 'departure_energy_deficit': float(deficit), 'departure_delay': float(dep_delay)})
            queue.remove(vid)
            v['T_dep'] = None
            v['T_dep_sched'] = None
            v['station_sid'] = None
            v['station_enter_t'] = None
            v['dep_deadline_checked'] = False
            v['deb_control_deadline_checked'] = False
            v['target_departure_checked'] = False
            v['deb_admitted_session'] = False
            v['mode'] = 'idle'
            v['target'] = None
            v['E_tar'] = None
            if self.adaptive_deb_enabled:
                v['charge_arrival_energy'] = None
            v['fixed_charge_power'] = None
            v['locked'] = False
            self.charged_last += 1
            released.append(int(vid))
        return released

    def apply_station_powers(self, station_id: int, plan: Dict[int, Tuple[float, float]], sub: int, allow_scaling: bool=True, deb_mode: bool=False) -> Dict[int, Tuple[float, float]]:
        """Execute station powers with strict departure-energy semantics.

        Shared by DEB and No-DEB. It enforces:
          1) FCFS port access;
          2) station aggregate charging-power capacity;
          3) strict actual departure only when E >= E_tar.

        Scheduled-departure readiness is recorded against T_dep_sched for all
        vehicles in the station queue, including waiting vehicles. Vehicles that
        become ready and depart before T_dep_sched are counted as on-time ready.
        """
        hours = self.tcfg.dt_lower_sec / 3600.0
        queue = self.station_data[station_id]['queue']
        executed: Dict[int, Tuple[float, float]] = {}
        t_start = self.t_sec + self.tcfg.dt_lower_sec * sub
        t_now = t_start + self.tcfg.dt_lower_sec
        arrived_for_power = {int(vid) for vid in queue if self.veh.get(int(vid), {}).get('station_enter_t', None) is None or float(self.veh[int(vid)]['station_enter_t']) <= float(t_start) + 1e-09}
        eligible = [vid for vid in queue if vid in plan and int(vid) in arrived_for_power]
        active_vids = eligible[:max(0, int(self.scfg.ports_per_station))]
        if hasattr(self, '_step_wait_tracker'):
            self._step_wait_tracker.record_station(sub, station_id, arrived_for_power, active_vids)
        if not active_vids:
            if deb_mode:
                self._audit_waiting_deb_boundaries(station_id, queue, active_vids, t_start)
            for qvid in list(queue):
                enter_t = self.veh.get(int(qvid), {}).get('station_enter_t', None)
                if enter_t is not None and float(enter_t) > float(t_now) + 1e-09:
                    continue
                self._record_departure_deadline_if_due(int(qvid), float(t_now))
                self._record_target_departure_deadline_if_due(int(qvid), float(t_now), controller='DEB' if deb_mode else 'no-DEB')
            if deb_mode:
                self._release_ready_station_vehicles(station_id, t_now, deb_mode=True)
            return executed
        raw_cmds: List[Tuple[int, float, float]] = []
        deb_reqs: Dict[int, Dict[str, float]] = {}
        station_required_power_sum = 0.0
        for vid in active_vids:
            (Pc, Pd) = plan.get(vid, (0.0, 0.0))
            Pc = max(0.0, float(Pc))
            Pd = max(0.0, float(Pd))
            Pc = min(Pc, float(self.scfg.P_c_max))
            raw_cmds.append((vid, Pc, Pd))
            if deb_mode:
                req = self._deb_next_step_requirement(self.veh[int(vid)], float(t_start), station_id=station_id)
                deb_reqs[int(vid)] = req
                station_required_power_sum += float(req['P_req'])
        P_cap = float(self.station_data[station_id].get('P_cs_max', self.scfg.P_cs_max))
        if deb_mode and station_required_power_sum > P_cap + 1e-06:
            self.deb_infeasible_last += 1
            self.deb_infeasible_total += 1
            self._log_deb_debug('required_power_exceeds_station_capacity', {'variant_name': 'with-DEB', 'station_id': int(station_id), 'current_time': float(t_start), 'delta_t_sec': float(self.tcfg.dt_lower_sec), 'station_required_power_sum': float(station_required_power_sum), 'station_transformer_capacity': float(P_cap), 'station_num_ports': int(self.scfg.ports_per_station), 'chi': float(getattr(self.scfg, 'deb_power_chi', 0.8))})
            if self._deb_debug_enabled():
                raise RuntimeError(f'DEB required power exceeds station capacity: station={station_id}, sum_p_req={station_required_power_sum:.6f}, P_cap={P_cap:.6f}')
        capped_cmds: List[Tuple[int, float, float]] = []
        for (vid, Pc, Pd) in raw_cmds:
            v_cap = self.veh[int(vid)]
            E0_cap = float(v_cap['E'])
            E_tar_cap = v_cap.get('E_tar', None)
            if E_tar_cap is not None:
                denom_exec = max(1e-09, float(self.scfg.eta_c) * hours)
                p_to_target_exec = max(0.0, (float(E_tar_cap) - E0_cap) / denom_exec)
                Pc = min(float(Pc), float(p_to_target_exec))
            capped_cmds.append((int(vid), float(max(0.0, Pc)), float(Pd)))
        raw_cmds = capped_cmds
        total_Pc = sum((Pc for (_, Pc, _) in raw_cmds))
        if total_Pc > P_cap + (0.0 if deb_mode else 1e-09):
            if allow_scaling:
                scale = P_cap / max(1e-09, total_Pc)
            else:
                controller = 'DEB' if deb_mode else 'Fixed no-DEB'
                raise RuntimeError(f'{controller} charging violates station capacity: station={station_id}, total_Pc={total_Pc:.6f}, P_cap={P_cap:.6f}')
        else:
            scale = 1.0
        for (vid, Pc_cmd, Pd_cmd) in raw_cmds:
            v = self.veh[vid]
            Pc = float(Pc_cmd * scale)
            Pd = float(Pd_cmd)
            E0 = float(v['E'])
            dE_cmd = float(self.scfg.eta_c) * Pc * hours
            E1 = softclip(E0 + dE_cmd, 0.0, float(v['B']))
            E_tar_exec = v.get('E_tar', None)
            if E_tar_exec is not None and E0 <= float(E_tar_exec) + 1e-07:
                E1 = min(E1, float(E_tar_exec))
            v['E'] = E1
            dE_act = E1 - E0
            self._energy_acc['charge_batt_kwh'] += float(dE_act)
            self._energy_acc['grid_buy_kwh'] += float(dE_act) / max(1e-09, float(self.scfg.eta_c))
            executed[vid] = (Pc, Pd)
            if deb_mode:
                req = deb_reqs.get(int(vid), {})
                E_min_next = float(req.get('E_min_next', -1e+18))
                P_req = float(req.get('P_req', 0.0))
                P_max = float(req.get('P_max', self.scfg.P_c_max))
                deb_gap_next = float(E1 - E_min_next)
                t_next = float(t_start) + float(self.tcfg.dt_lower_sec)
                T_dep_req = float(req.get('T_dep', v.get('T_dep', t_now)))
                final_step_flag = abs(t_next - T_dep_req) <= max(1e-06, 0.5 * float(self.tcfg.dt_lower_sec))
                target_alignment_error = abs(E_min_next - float(req.get('E_tar', v.get('E_tar', E_min_next))))
                violation_reasons: List[str] = []
                if not np.isfinite(E0) or not np.isfinite(E1) or (not np.isfinite(Pc)):
                    violation_reasons.append('non_finite_value')
                if Pc < -1e-06:
                    violation_reasons.append('negative_p_alloc')
                if Pc > P_max + 1e-06:
                    violation_reasons.append('p_alloc_gt_p_max')
                if P_req > P_max + 1e-06:
                    violation_reasons.append('p_req_gt_p_max')
                if Pc + 1e-06 < P_req:
                    violation_reasons.append('p_alloc_lt_p_req')
                if deb_gap_next < -1e-06:
                    violation_reasons.append('boundary_gap_negative')
                if final_step_flag and target_alignment_error > 1e-05:
                    violation_reasons.append('t_dep_alignment_issue')
                violates = len(violation_reasons) > 0
                debug_fields = {'variant_name': 'with-DEB', 'vehicle_id': int(vid), 'station_id': int(station_id), 'current_time': float(t_start), 'delta_t_sec': float(self.tcfg.dt_lower_sec), 'E_now': float(E0), 'E_next': float(E1), 'E_target': float(req.get('E_tar', v.get('E_tar', 0.0))), 'E_min_now': float(req.get('E_min_now', 0.0)), 'E_min_next': float(E_min_next), 'E_max_next': float(req.get('E_max_next', 0.0)), 'T_dep': float(req.get('T_dep', v.get('T_dep', t_now))), 'remaining_time_sec': float(req.get('remaining_time_sec', 0.0)), 'P_req': float(P_req), 'P_alloc': float(Pc), 'P_max': float(P_max), 'P_req_gt_P_max': bool(P_req > P_max + 1e-06), 'P_eff_i': float(req.get('P_eff', 0.0)), 'chi': float(req.get('deb_power_chi', getattr(self.scfg, 'deb_power_chi', 0.8))), 'station_required_power_sum': float(station_required_power_sum), 'station_allocated_power_sum': float(total_Pc * scale), 'station_transformer_capacity': float(P_cap), 'station_num_ports': int(req.get('station_num_ports', self.scfg.ports_per_station)), 'DEB_gap_next': float(deb_gap_next), 'boundary_violation_flag': bool(deb_gap_next < -1e-06), 'final_substep_to_T_dep': bool(final_step_flag), 'target_alignment_error': float(target_alignment_error), 'violation_reasons': ','.join(violation_reasons)}
                if self._deb_debug_enabled():
                    self._log_deb_debug('next_step_feasibility', debug_fields)
                if violates:
                    self.deb_next_step_violation_last += 1
                    self.deb_next_step_violation_total += 1
                    self._log_deb_debug('next_step_feasibility_violation', debug_fields)
                    if self._deb_debug_enabled():
                        raise RuntimeError('DEB next-step feasibility violation: ' + str(debug_fields))
        if deb_mode:
            self._audit_waiting_deb_boundaries(station_id, queue, active_vids, t_start)
        for qvid in list(queue):
            enter_t = self.veh.get(int(qvid), {}).get('station_enter_t', None)
            if enter_t is not None and float(enter_t) > float(t_now) + 1e-09:
                continue
            self._record_departure_deadline_if_due(int(qvid), float(t_now))
            self._record_target_departure_deadline_if_due(int(qvid), float(t_now), controller='DEB' if deb_mode else 'no-DEB')
        self._release_ready_station_vehicles(station_id, t_now, deb_mode=deb_mode, eligible_ids=None if deb_mode else active_vids)
        return executed
