"""Rule-based scheduling and rolling-horizon MILP policies."""
from __future__ import annotations
from typing import Dict, List, Any, Optional, Tuple
import time
import numpy as np
try:
    from scipy.optimize import milp, LinearConstraint, Bounds
    SCIPY_MILP_AVAILABLE = True
except Exception:
    milp = None
    LinearConstraint = None
    Bounds = None
    SCIPY_MILP_AVAILABLE = False
_SCIPY_MILP_WARNING_EMITTED = False

def _idle(actions: List[Dict[str, Any]]) -> Dict[str, Any]:
    for a in actions:
        if a.get('type') in ('idle', 'noop'):
            return a
    return {'type': 'idle', 'target': None, 'rank': 0}

def _noop() -> Dict[str, Any]:
    return {'type': 'noop', 'target': None, 'rank': 0}

def _vehicle_soc(env, vid: int) -> float:
    v = env.veh[int(vid)]
    return float(v.get('E', 0.0)) / max(1e-09, float(v.get('B', 1.0)))

def _action_station_id(action: Dict[str, Any]) -> Optional[int]:
    target = action.get('target', None)
    if target is None:
        return None
    if isinstance(target, tuple) and len(target) >= 2:
        target = target[1]
    try:
        return int(target)
    except Exception:
        return None

def _order_by_id(env, order_id: Any) -> Optional[Dict[str, Any]]:
    try:
        oid = int(order_id)
    except Exception:
        return None
    for order in list(getattr(env, 'pending', [])):
        if int(order.get('id', -1)) == oid:
            return order
    active = getattr(env, 'active', {}) or {}
    order = active.get(oid, None)
    return order if isinstance(order, dict) else None

def _get_deadline(env, action: Dict[str, Any]) -> Optional[float]:
    for key in ('pickup_deadline', 'latest_pickup', 'deadline'):
        if action.get(key, None) is not None:
            try:
                return float(action[key])
            except Exception:
                return None
    order = _order_by_id(env, action.get('order_id', None))
    if order is None:
        return None
    for key in ('pickup_deadline', 'latest_pickup', 'deadline'):
        if order.get(key, None) is not None:
            try:
                return float(order[key])
            except Exception:
                return None
    return None

def _safe_dist(env, src: Any, dst: Any, default: float=0.0) -> float:
    try:
        return float(env._dist_nodes(int(src), int(dst)))
    except Exception:
        return float(default)

def _safe_time(env, src: Any, dst: Any, default: float=0.0) -> float:
    try:
        return float(env._time_nodes(int(src), int(dst)))
    except Exception:
        return float(default)

def _reward_per_km(env) -> float:
    if hasattr(env, 'reward_per_km'):
        return float(getattr(env, 'reward_per_km'))
    return float(getattr(getattr(env, 'dcfg', object()), 'reward_per_km', 2.0))

def _cost_per_km(env) -> float:
    if hasattr(env, 'cost_per_km'):
        return float(getattr(env, 'cost_per_km'))
    return float(getattr(getattr(env, 'fcfg', object()), 'cost_per_km', 0.2))

class RuleBasedPolicy:

    def __init__(self, soc_threshold: float=0.1, mid_soc_threshold: float=0.3, w_pickup_time: float=0.05, w_slack_violation: float=5.0, w_queue: float=1.0):
        self.soc_threshold = float(soc_threshold)
        self.mid_soc_threshold = float(mid_soc_threshold)
        self.w_pickup_time = float(w_pickup_time)
        self.w_slack_violation = float(w_slack_violation)
        self.w_queue = float(w_queue)

    def act(self, env, vid: int, candidate_actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        v = env.veh[int(vid)]
        if bool(v.get('locked', False)):
            return _noop()
        soc = _vehicle_soc(env, int(vid))
        if soc <= self._effective_soc_threshold(env):
            return self._choose_charge(env, vid, candidate_actions) or self._idle(candidate_actions)
        order = self._choose_order(env, vid, candidate_actions)
        if order is not None:
            return order
        if soc <= self.mid_soc_threshold:
            charge = self._choose_charge(env, vid, candidate_actions)
            if charge is not None:
                return charge
        reloc = self._choose_reloc(env, vid, candidate_actions)
        if reloc is not None:
            return reloc
        return self._idle(candidate_actions)

    def _effective_soc_threshold(self, env) -> float:
        return float(getattr(env, 'soc_threshold', self.soc_threshold))

    def _choose_charge(self, env, vid: int, actions: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        best: Tuple[float, Optional[Dict[str, Any]]] = (-np.inf, None)
        current_node = env.veh[int(vid)].get('node', None)
        for a in actions:
            if a.get('type') != 'charge' or a.get('target', None) is None:
                continue
            sid = _action_station_id(a)
            if sid is None:
                score = 0.0
            else:
                station = getattr(env, 'station_data', {}).get(int(sid), {})
                station_node = station.get('node', current_node)
                dist = _safe_dist(env, current_node, station_node, default=0.0)
                queue_len = len(station.get('queue', [])) if isinstance(station, dict) else 0
                score = -float(dist) - self.w_queue * float(queue_len)
            if score > best[0]:
                best = (score, a)
        return best[1]

    def _choose_order(self, env, vid: int, actions: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        best: Tuple[float, Optional[Dict[str, Any]]] = (-np.inf, None)
        for a in actions:
            if a.get('type') != 'order' or a.get('order_id', None) is None:
                continue
            score = self._order_score(env, vid, a)
            if score > best[0]:
                best = (score, a)
        return best[1]

    def _order_score(self, env, vid: int, action: Dict[str, Any]) -> float:
        try:
            current_node = env.veh[int(vid)]['node']
            pickup = action.get('pickup_node', action.get('target', None))
            if pickup is None:
                return -np.inf
            drop = action.get('drop_node', pickup)
            pickup_dist = _safe_dist(env, current_node, pickup, default=0.0)
            trip_dist = _safe_dist(env, pickup, drop, default=0.0)
            pickup_time = _safe_time(env, current_node, pickup, default=0.0)
            deadline = _get_deadline(env, action)
            lateness_proxy_min = 0.0
            if deadline is not None:
                slack_sec = float(deadline) - float(getattr(env, 't_sec', 0.0))
                lateness_proxy_min = max(0.0, float(pickup_time) - slack_sec) / 60.0
            return _reward_per_km(env) * trip_dist - _cost_per_km(env) * pickup_dist - self.w_pickup_time * (pickup_time / 60.0) - self.w_slack_violation * lateness_proxy_min
        except Exception:
            return -np.inf

    def _choose_reloc(self, env, vid: int, actions: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        reloc_actions = [a for a in actions if a.get('type') == 'reloc' and a.get('target', None) is not None]
        if not reloc_actions:
            return None
        current_node = env.veh[int(vid)].get('node', None)
        pending = list(getattr(env, 'pending', []))
        if pending:

            def score(a: Dict[str, Any]) -> float:
                target = a.get('target', current_node)
                nearest_order = min((_safe_dist(env, target, o.get('pickup_node', target), default=0.0) for o in pending))
                travel = _safe_dist(env, current_node, target, default=0.0)
                return -(nearest_order + 0.1 * travel)
        else:

            def score(a: Dict[str, Any]) -> float:
                return -_safe_dist(env, current_node, a.get('target', current_node), default=0.0)
        return max(reloc_actions, key=score)

    def _idle(self, actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        return _idle(actions)

class RollingHorizonMILPBaseline:
    """
    H-step receding-horizon MILP trajectory-selection baseline.

    The MILP selects one candidate H-step trajectory per vehicle, but only the
    first action of the selected trajectory is executed by the environment.
    Setting rh_horizon=1 keeps the old one-step action-assignment MILP mode for
    debugging and comparison.
    """

    def __init__(self, soc_threshold: float=0.3, mid_soc_threshold: float=0.45, w_pickup_time: float=0.05, w_slack_violation: float=5.0, w_queue: float=1.0, w_charge_distance: float=1.0, w_idle: float=0.01, rh_horizon: int=3, rh_max_orders_per_vehicle: int=5, rh_max_stations_per_vehicle: int=3, rh_max_trajectories_per_vehicle: int=30, rh_solver_time_limit: float=10.0, time_limit_sec: Optional[float]=None):
        self.soc_threshold = float(soc_threshold)
        self.mid_soc_threshold = float(mid_soc_threshold)
        self.w_pickup_time = float(w_pickup_time)
        self.w_slack_violation = float(w_slack_violation)
        self.w_queue = float(w_queue)
        self.w_charge_distance = float(w_charge_distance)
        self.w_idle = float(w_idle)
        self._greedy_fallback = RollingHorizonBaseline(soc_threshold=soc_threshold, mid_soc_threshold=mid_soc_threshold, w_pickup_time=w_pickup_time, w_slack_violation=w_slack_violation, w_queue=w_queue, w_charge_distance=w_charge_distance, w_idle=w_idle)
        if time_limit_sec is not None:
            rh_solver_time_limit = float(time_limit_sec)
        self.rh_horizon = max(1, int(rh_horizon))
        self.rh_max_orders_per_vehicle = max(1, int(rh_max_orders_per_vehicle))
        self.rh_max_stations_per_vehicle = max(1, int(rh_max_stations_per_vehicle))
        self.rh_max_trajectories_per_vehicle = max(1, int(rh_max_trajectories_per_vehicle))
        self.time_limit_sec = float(rh_solver_time_limit)
        self.last_solver_status = 'not_run'
        self.last_solver_time_sec = 0.0
        self.last_solver_success = False
        self.last_mip_gap = None
        self.last_candidate_trajectories = 0
        self.last_num_binary_vars = 0
        self.last_num_constraints = 0
        self.last_T_solve = 0.0
        self.last_timing = {'candidate_generation_sec': 0.0, 'model_build_sec': 0.0, 'solver_optimization_sec': 0.0, 'solution_extraction_sec': 0.0}
        self.solver_calls = 0
        self.solver_successes = 0
        self.solver_time_total_sec = 0.0
        self.T_solve_total_sec = 0.0

    def plan(self, env, agent_ids: List[int], candidate_map: Dict[int, List[Dict[str, Any]]]) -> Dict[int, Dict[str, Any]]:
        if int(getattr(self, 'rh_horizon', 1)) <= 1:
            return self._plan_one_step_milp(env, agent_ids, candidate_map)
        return self._plan_hstep_milp(env, agent_ids, candidate_map)

    def _plan_one_step_milp(self, env, agent_ids: List[int], candidate_map: Dict[int, List[Dict[str, Any]]]) -> Dict[int, Dict[str, Any]]:
        global _SCIPY_MILP_WARNING_EMITTED
        if not SCIPY_MILP_AVAILABLE:
            if not _SCIPY_MILP_WARNING_EMITTED:
                print('[RHO-MILP] scipy.optimize.milp unavailable; fallback to rho_greedy.')
                _SCIPY_MILP_WARNING_EMITTED = True
            self._record_solver('fallback_no_scipy', success=False, elapsed=0.0)
            return self._greedy_fallback.plan(env, agent_ids, candidate_map)
        t0 = time.perf_counter()
        try:
            (records, lb, ub) = self._build_records(env, agent_ids, candidate_map)
            n_vars = len(records)
            if n_vars == 0:
                self._record_solver('no_variables', success=False, elapsed=time.perf_counter() - t0)
                return {}
            c = -np.asarray([float(r['score']) for r in records], dtype=np.float64)
            integrality = np.ones(n_vars, dtype=np.int8)
            constraints = self._build_constraints(records, [int(v) for v in agent_ids])
            self.last_candidate_trajectories = int(n_vars)
            self.last_num_binary_vars = int(n_vars)
            self.last_num_constraints = int(sum((getattr(con, 'A', np.zeros((0, 0))).shape[0] for con in constraints)))
            res = milp(c=c, integrality=integrality, bounds=Bounds(np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)), constraints=constraints, options={'time_limit': self.time_limit_sec})
            elapsed = time.perf_counter() - t0
            self.last_mip_gap = getattr(res, 'mip_gap', None)
            if bool(getattr(res, 'success', False)) and getattr(res, 'x', None) is not None:
                self._record_solver('success', success=True, elapsed=elapsed)
                return self._decode_solution(records, np.asarray(res.x, dtype=np.float64), agent_ids)
            message = str(getattr(res, 'message', 'milp_failed'))[:120]
            self._record_solver(f'fallback_milp_failed:{message}', success=False, elapsed=elapsed)
            return self._greedy_fallback.plan(env, agent_ids, candidate_map)
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self._record_solver(f'fallback_exception:{type(exc).__name__}', success=False, elapsed=elapsed)
            return self._greedy_fallback.plan(env, agent_ids, candidate_map)

    def _effective_soc_threshold(self, env) -> float:
        return self._greedy_fallback._effective_soc_threshold(env)

    def _order_score(self, env, vid: int, action: Dict[str, Any]) -> float:
        return self._greedy_fallback._order_score(env, vid, action)

    def _energy_estimate(self, env, src: int, dst: int) -> Optional[float]:
        return self._greedy_fallback._energy_estimate(env, src, dst)

    def _record_solver(self, status: str, success: bool, elapsed: float) -> None:
        self.last_solver_status = str(status)
        self.last_solver_success = bool(success)
        self.last_solver_time_sec = float(max(0.0, elapsed))
        self.last_T_solve = float(max(0.0, elapsed))
        self.solver_calls += 1
        if success:
            self.solver_successes += 1
        self.solver_time_total_sec += float(max(0.0, elapsed))
        self.T_solve_total_sec += float(max(0.0, elapsed))

    def _plan_hstep_milp(self, env, agent_ids: List[int], candidate_map: Dict[int, List[Dict[str, Any]]]) -> Dict[int, Dict[str, Any]]:
        global _SCIPY_MILP_WARNING_EMITTED
        self.last_candidate_trajectories = 0
        self.last_num_binary_vars = 0
        self.last_num_constraints = 0
        self.last_mip_gap = None
        self.last_timing = {'candidate_generation_sec': 0.0, 'model_build_sec': 0.0, 'solver_optimization_sec': 0.0, 'solution_extraction_sec': 0.0}
        if not SCIPY_MILP_AVAILABLE:
            if not _SCIPY_MILP_WARNING_EMITTED:
                print('[RHO-MILP] scipy.optimize.milp unavailable; fallback to rho_greedy.')
                _SCIPY_MILP_WARNING_EMITTED = True
            self._record_solver('fallback_no_scipy', success=False, elapsed=0.0)
            return self._greedy_fallback.plan(env, agent_ids, candidate_map)
        t_total = time.perf_counter()
        try:
            t0 = time.perf_counter()
            (trajectories, lb, ub) = self._generate_candidate_trajectories(env, agent_ids, candidate_map)
            self.last_timing['candidate_generation_sec'] = time.perf_counter() - t0
            self.last_candidate_trajectories = int(len(trajectories))
            self.last_num_binary_vars = int(len(trajectories))
            if not trajectories:
                elapsed = time.perf_counter() - t_total
                self._record_solver('fallback_no_trajectories', success=False, elapsed=elapsed)
                return self._greedy_fallback.plan(env, agent_ids, candidate_map)
            t0 = time.perf_counter()
            c = -np.asarray([float(tr['score']) for tr in trajectories], dtype=np.float64)
            integrality = np.ones(len(trajectories), dtype=np.int8)
            (constraints, num_constraints) = self._build_horizon_constraints(trajectories, [int(v) for v in agent_ids], env)
            self.last_num_constraints = int(num_constraints)
            bounds = Bounds(np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64))
            self.last_timing['model_build_sec'] = time.perf_counter() - t0
            t0 = time.perf_counter()
            res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints, options={'time_limit': float(self.time_limit_sec)})
            self.last_timing['solver_optimization_sec'] = time.perf_counter() - t0
            self.last_mip_gap = getattr(res, 'mip_gap', None)
            if bool(getattr(res, 'success', False)) and getattr(res, 'x', None) is not None:
                t0 = time.perf_counter()
                joint_actions = self._decode_trajectory_solution(trajectories, np.asarray(res.x, dtype=np.float64), agent_ids, candidate_map)
                self.last_timing['solution_extraction_sec'] = time.perf_counter() - t0
                elapsed = time.perf_counter() - t_total
                self._record_solver('success', success=True, elapsed=elapsed)
                return joint_actions
            message = str(getattr(res, 'message', 'milp_failed'))[:120]
            elapsed = time.perf_counter() - t_total
            self._record_solver(f'fallback_milp_failed:{message}', success=False, elapsed=elapsed)
            return self._greedy_fallback.plan(env, agent_ids, candidate_map)
        except Exception as exc:
            elapsed = time.perf_counter() - t_total
            self._record_solver(f'fallback_exception:{type(exc).__name__}', success=False, elapsed=elapsed)
            return self._greedy_fallback.plan(env, agent_ids, candidate_map)

    def _generate_candidate_trajectories(self, env, agent_ids: List[int], candidate_map: Dict[int, List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], List[float], List[float]]:
        trajectories: List[Dict[str, Any]] = []
        lb: List[float] = []
        ub: List[float] = []
        for vid in [int(v) for v in agent_ids]:
            actions = list(candidate_map.get(vid, []))
            if not actions:
                actions = [{'type': 'idle', 'target': None, 'rank': 0}]
            trajs = self._generate_vehicle_trajectories(env, vid, actions)
            if not trajs:
                trajs = [self._idle_trajectory(env, vid, actions)]
            fallback_traj = None
            for tr in trajs:
                if tr.get('first_action', {}).get('type') in ('idle', 'noop'):
                    fallback_traj = tr
                    break
            if fallback_traj is None:
                fallback_traj = self._idle_trajectory(env, vid, actions)
            trajs = sorted(trajs, key=lambda tr: float(tr.get('score', -np.inf)), reverse=True)
            trajs = trajs[:self.rh_max_trajectories_per_vehicle]
            if not any((tr.get('first_action', {}).get('type') in ('idle', 'noop') for tr in trajs)):
                if len(trajs) >= self.rh_max_trajectories_per_vehicle:
                    trajs[-1] = fallback_traj
                else:
                    trajs.append(fallback_traj)
            if not any((not bool(tr.get('is_forbidden', False)) for tr in trajs)):
                trajs.append(self._idle_trajectory(env, vid, actions))
            for (k, traj) in enumerate(trajs):
                traj['vid'] = int(vid)
                traj['trajectory_index'] = int(k)
                forbidden = bool(traj.get('is_forbidden', False))
                trajectories.append(traj)
                lb.append(0.0)
                ub.append(0.0 if forbidden else 1.0)
        return (trajectories, lb, ub)

    def _generate_vehicle_trajectories(self, env, vid: int, actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        v = env.veh[int(vid)]
        if bool(v.get('locked', False)):
            return [self._noop_trajectory(env, vid)]
        trajs: List[Dict[str, Any]] = [self._idle_trajectory(env, vid, actions)]
        soc = _vehicle_soc(env, int(vid))
        threshold = self._effective_soc_threshold(env)
        charge_actions = [a for a in actions if a.get('type') == 'charge' and a.get('target', None) is not None]
        charge_actions = sorted(charge_actions, key=lambda a: self._charge_score(env, vid, a), reverse=True)
        for action in charge_actions[:self.rh_max_stations_per_vehicle]:
            tr = self._charge_trajectory(env, vid, action)
            if tr is not None:
                trajs.append(tr)
        if soc <= threshold:
            return trajs
        reloc_actions = [a for a in actions if a.get('type') == 'reloc' and a.get('target', None) is not None]
        reloc_actions = sorted(reloc_actions, key=lambda a: self._reloc_score(env, vid, a), reverse=True)
        for action in reloc_actions[:max(1, min(3, len(reloc_actions)))]:
            tr = self._reloc_trajectory(env, vid, action)
            if tr is not None:
                trajs.append(tr)
        order_actions = [a for a in actions if a.get('type') == 'order' and a.get('order_id', None) is not None]
        order_actions = sorted(order_actions, key=lambda a: self._order_score(env, vid, a), reverse=True)
        order_actions = order_actions[:self.rh_max_orders_per_vehicle]
        trajs.extend(self._order_trajectories(env, vid, order_actions))
        return trajs

    def _noop_trajectory(self, env, vid: int) -> Dict[str, Any]:
        action = {'type': 'noop', 'target': None, 'rank': 0}
        E = float(env.veh[int(vid)].get('E', 0.0))
        return self._trajectory(vid=vid, actions=[action for _ in range(self.rh_horizon)], score=0.0, served_order_ids=[], energy_profile=[E for _ in range(self.rh_horizon)], station_occupancy={}, charging_power={})

    def _idle_trajectory(self, env, vid: int, actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        first = _idle(actions)
        E = float(env.veh[int(vid)].get('E', 0.0))
        penalty = float(self.w_idle) * float(self.rh_horizon)
        penalty += self._terminal_low_soc_penalty(env, vid, E)
        terminal_value = self._expected_demand_terminal_value(env, int(env.veh[int(vid)].get('node', 0)))
        return self._trajectory(vid=vid, actions=[first] + [{'type': 'idle', 'target': None, 'rank': 0} for _ in range(max(0, self.rh_horizon - 1))], score=float(terminal_value) - penalty, served_order_ids=[], energy_profile=[E for _ in range(self.rh_horizon)], station_occupancy={}, charging_power={})

    def _charge_trajectory(self, env, vid: int, action: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            sid = _action_station_id(action)
            if sid is None:
                return None
            v = env.veh[int(vid)]
            node = int(v['node'])
            station = getattr(env, 'station_data', {}).get(int(sid), {})
            station_node = int(station.get('node', node))
            dt = float(getattr(env.tcfg, 'dt_upper_sec', 1.0))
            travel_t = _safe_time(env, node, station_node, default=0.0)
            if travel_t > self.rh_horizon * dt + 1e-09:
                return None
            e_travel = self._energy_estimate(env, node, station_node)
            if e_travel is None:
                e_travel = _safe_dist(env, node, station_node, default=0.0) * float(getattr(env.fcfg, 'kwh_per_km', 0.2))
            E = float(v.get('E', 0.0)) - float(e_travel)
            E_min = float(v.get('E_min', 0.0))
            if E < E_min - 1e-09:
                return None
            P = self._fixed_charge_power(env, int(sid))
            if P > float(getattr(env.scfg, 'P_c_max', P)) + 1e-09:
                return None
            eta = float(getattr(env.scfg, 'eta_c', 1.0))
            B = float(v.get('B', max(E, 1.0)))
            E_tar = min(B, max(E, float(getattr(env.scfg, 'target_soc', 0.8)) * B))
            arrival_h = max(0, int(np.ceil(max(0.0, travel_t) / max(1e-09, dt))) - 1)
            station_occupancy: Dict[Tuple[int, int], float] = {}
            charging_power: Dict[Tuple[int, int], float] = {}
            energy_profile: List[float] = []
            score = self._charge_score(env, vid, action) - float(e_travel) * _cost_per_km(env)
            for h in range(self.rh_horizon):
                if h >= arrival_h and E < E_tar - 1e-06:
                    station_occupancy[int(sid), int(h)] = 1.0
                    charging_power[int(sid), int(h)] = float(P)
                    add_kwh = float(P) * dt / 3600.0 * eta
                    E = min(B, E + add_kwh)
                    score -= float(P) * dt / 3600.0 * float(getattr(env.scfg, 'price_buy', 0.15))
                energy_profile.append(float(E))
            score -= self._energy_risk_penalty(env, vid, E)
            score -= self._terminal_low_soc_penalty(env, vid, E)
            return self._trajectory(vid=vid, actions=[action] + [{'type': 'noop', 'target': None, 'rank': 0} for _ in range(max(0, self.rh_horizon - 1))], score=score, served_order_ids=[], energy_profile=energy_profile, station_occupancy=station_occupancy, charging_power=charging_power)
        except Exception:
            return None

    def _reloc_trajectory(self, env, vid: int, action: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            v = env.veh[int(vid)]
            node = int(v['node'])
            target = action.get('target', None)
            if target is None:
                return None
            target = int(target)
            dt = float(getattr(env.tcfg, 'dt_upper_sec', 1.0))
            travel_t = _safe_time(env, node, target, default=0.0)
            if travel_t > self.rh_horizon * dt + 1e-09:
                return None
            e = self._energy_estimate(env, node, target)
            if e is None:
                e = _safe_dist(env, node, target, default=0.0) * float(getattr(env.fcfg, 'kwh_per_km', 0.2))
            E = float(v.get('E', 0.0)) - float(e)
            if E < float(v.get('E_min', 0.0)) - 1e-09:
                return None
            profile = self._flat_profile_after_event(float(v.get('E', 0.0)), E, travel_t, self.rh_horizon, dt)
            terminal_value = self._expected_demand_terminal_value(env, target)
            score = self._reloc_score(env, vid, action) + terminal_value - self._energy_risk_penalty(env, vid, E) - self._terminal_low_soc_penalty(env, vid, E)
            return self._trajectory(vid=vid, actions=[action] + [{'type': 'idle', 'target': None, 'rank': 0} for _ in range(max(0, self.rh_horizon - 1))], score=score, served_order_ids=[], energy_profile=profile, station_occupancy={}, charging_power={})
        except Exception:
            return None

    def _order_trajectories(self, env, vid: int, order_actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not order_actions:
            return []
        v = env.veh[int(vid)]
        dt = float(getattr(env.tcfg, 'dt_upper_sec', 1.0))
        horizon_sec = float(self.rh_horizon) * dt
        initial = {'actions': [], 'action_steps': [], 'order_ids': [], 'node': int(v['node']), 'E': float(v.get('E', 0.0)), 'elapsed': 0.0, 'score': 0.0, 'events': []}
        beam = [initial]
        out: List[Dict[str, Any]] = []
        max_depth = min(self.rh_horizon, len(order_actions))
        for _depth in range(max_depth):
            new_beam: List[Dict[str, Any]] = []
            for state in beam:
                used = set((int(o) for o in state['order_ids']))
                for action in order_actions:
                    try:
                        oid = int(action.get('order_id'))
                    except Exception:
                        continue
                    if oid in used:
                        continue
                    nxt = self._append_order_state(env, vid, state, action, horizon_sec)
                    if nxt is None:
                        continue
                    new_beam.append(nxt)
                    terminal_value = self._expected_demand_terminal_value(env, int(nxt['node']))
                    score = float(nxt['score']) + terminal_value - self._energy_risk_penalty(env, vid, float(nxt['E'])) - self._terminal_low_soc_penalty(env, vid, float(nxt['E']))
                    profile = self._energy_profile_from_events(float(v.get('E', 0.0)), list(nxt['events']), self.rh_horizon, dt)
                    out.append(self._trajectory(vid=vid, actions=self._step_aligned_actions(list(nxt['actions']), list(nxt.get('action_steps', []))), score=score, served_order_ids=list(nxt['order_ids']), energy_profile=profile, station_occupancy={}, charging_power={}))
            new_beam = sorted(new_beam, key=lambda s: float(s['score']), reverse=True)
            beam = new_beam[:self.rh_max_trajectories_per_vehicle]
            if not beam:
                break
        return out

    def _append_order_state(self, env, vid: int, state: Dict[str, Any], action: Dict[str, Any], horizon_sec: float) -> Optional[Dict[str, Any]]:
        try:
            pickup = action.get('pickup_node', action.get('target', None))
            drop = action.get('drop_node', pickup)
            if pickup is None or drop is None:
                return None
            pickup = int(pickup)
            drop = int(drop)
            node = int(state['node'])
            t_pick = _safe_time(env, node, pickup, default=0.0)
            t_trip = _safe_time(env, pickup, drop, default=0.0)
            new_elapsed = float(state['elapsed']) + float(t_pick) + float(t_trip)
            if new_elapsed > horizon_sec + 1e-09:
                return None
            e_pick = self._energy_estimate(env, node, pickup)
            e_trip = self._energy_estimate(env, pickup, drop)
            if e_pick is None:
                e_pick = _safe_dist(env, node, pickup, default=0.0) * float(getattr(env.fcfg, 'kwh_per_km', 0.2))
            if e_trip is None:
                e_trip = _safe_dist(env, pickup, drop, default=0.0) * float(getattr(env.fcfg, 'kwh_per_km', 0.2))
            E = float(state['E']) - float(e_pick) - float(e_trip)
            E_min = float(env.veh[int(vid)].get('E_min', 0.0))
            if E < E_min - 1e-09:
                return None
            pickup_abs = float(getattr(env, 't_sec', 0.0)) + float(state['elapsed']) + float(t_pick)
            deadline = _get_deadline(env, action)
            lateness_min = 0.0
            if deadline is not None:
                lateness_min = max(0.0, pickup_abs - float(deadline)) / 60.0
            pickup_dist = _safe_dist(env, node, pickup, default=0.0)
            trip_dist = _safe_dist(env, pickup, drop, default=0.0)
            inc = _reward_per_km(env) * trip_dist - _cost_per_km(env) * (pickup_dist + trip_dist) - self.w_pickup_time * (float(t_pick) / 60.0) - self.w_slack_violation * lateness_min - self._energy_risk_penalty(env, vid, E)
            actions = list(state['actions']) + [action]
            dt = max(1e-09, float(horizon_sec) / max(1, int(self.rh_horizon)))
            action_step = int(min(max(0, self.rh_horizon - 1), max(0, np.floor(float(state['elapsed']) / dt))))
            action_steps = list(state.get('action_steps', [])) + [action_step]
            order_ids = list(state['order_ids']) + [int(action['order_id'])]
            events = list(state['events']) + [(float(new_elapsed), float(E))]
            return {'actions': actions, 'action_steps': action_steps, 'order_ids': order_ids, 'node': int(drop), 'E': float(E), 'elapsed': float(new_elapsed), 'score': float(state['score']) + float(inc), 'events': events}
        except Exception:
            return None

    def _step_aligned_actions(self, actions: List[Dict[str, Any]], action_steps: List[int]) -> List[Dict[str, Any]]:
        seq = [{'type': 'idle', 'target': None, 'rank': 0} for _ in range(self.rh_horizon)]
        for (action, step) in zip(actions, action_steps):
            h = int(min(max(0, int(step)), max(0, self.rh_horizon - 1)))
            seq[h] = action
        if actions and seq[0].get('type') == 'idle':
            seq[0] = actions[0]
        return seq

    def _trajectory(self, vid: int, actions: List[Dict[str, Any]], score: float, served_order_ids: List[int], energy_profile: List[float], station_occupancy: Dict[Tuple[int, int], float], charging_power: Dict[Tuple[int, int], float], is_forbidden: bool=False) -> Dict[str, Any]:
        full_actions = list(actions)
        if not full_actions:
            full_actions = [{'type': 'idle', 'target': None, 'rank': 0}]
        while len(full_actions) < self.rh_horizon:
            full_actions.append({'type': 'idle', 'target': None, 'rank': 0})
        profile = list(energy_profile)
        if not profile:
            profile = [0.0]
        while len(profile) < self.rh_horizon:
            profile.append(float(profile[-1]))
        return {'vid': int(vid), 'action_sequence': full_actions[:self.rh_horizon], 'first_action': full_actions[0], 'score': float(score), 'served_order_ids': [int(o) for o in served_order_ids], 'energy_profile': [float(x) for x in profile[:self.rh_horizon]], 'station_occupancy': dict(station_occupancy), 'charging_power': dict(charging_power), 'is_forbidden': bool(is_forbidden)}

    def _fixed_charge_power(self, env, sid: int) -> float:
        station = getattr(env, 'station_data', {}).get(int(sid), {})
        P_cap = float(station.get('P_cs_max', getattr(env.scfg, 'P_cs_max', 0.0)))
        ports = max(1, int(getattr(env.scfg, 'ports_per_station', 1)))
        return float(max(0.0, min(float(getattr(env.scfg, 'P_c_max', 0.0)), P_cap / float(ports))))

    def _terminal_low_soc_penalty(self, env, vid: int, E: float) -> float:
        v = env.veh[int(vid)]
        B = float(v.get('B', 1.0))
        target_E = float(self.mid_soc_threshold) * B
        return 2.0 * max(0.0, target_E - float(E))

    def _energy_risk_penalty(self, env, vid: int, E: float) -> float:
        v = env.veh[int(vid)]
        B = float(v.get('B', 1.0))
        soft_floor = max(float(v.get('E_min', 0.0)), float(self.soc_threshold) * B)
        return 1.0 * max(0.0, soft_floor - float(E))

    def _expected_demand_terminal_value(self, env, node: int) -> float:
        """Small terminal value from the demand model, without sampling future orders."""
        try:
            (demand_mean, _) = env._demand_stats()
            expected = float(demand_mean)
        except Exception:
            expected = float(getattr(getattr(env, 'dcfg', object()), 'lam_base', 0.0)) * float(getattr(getattr(env, 'fcfg', object()), 'N', 1.0))
        return 0.01 * max(0.0, expected)

    def _flat_profile_after_event(self, E0: float, E1: float, event_t: float, H: int, dt: float) -> List[float]:
        profile: List[float] = []
        for h in range(int(H)):
            profile.append(float(E1 if (h + 1) * dt >= float(event_t) else E0))
        return profile

    def _energy_profile_from_events(self, E0: float, events: List[Tuple[float, float]], H: int, dt: float) -> List[float]:
        events = sorted(((float(t), float(e)) for (t, e) in events))
        profile: List[float] = []
        idx = 0
        current = float(E0)
        for h in range(int(H)):
            t_h = float(h + 1) * float(dt)
            while idx < len(events) and events[idx][0] <= t_h + 1e-09:
                current = float(events[idx][1])
                idx += 1
            profile.append(float(current))
        return profile

    def _build_horizon_constraints(self, trajectories: List[Dict[str, Any]], agent_ids: List[int], env) -> Tuple[List[Any], int]:
        n_vars = len(trajectories)
        constraints: List[Any] = []
        num_rows = 0
        A_vehicle = np.zeros((len(agent_ids), n_vars), dtype=np.float64)
        vid_to_row = {int(vid): row for (row, vid) in enumerate(agent_ids)}
        for (col, traj) in enumerate(trajectories):
            row = vid_to_row.get(int(traj['vid']), None)
            if row is not None:
                A_vehicle[row, col] = 1.0
        constraints.append(LinearConstraint(A_vehicle, np.ones(len(agent_ids)), np.ones(len(agent_ids))))
        num_rows += len(agent_ids)
        order_ids = sorted({int(oid) for traj in trajectories for oid in traj.get('served_order_ids', [])})
        if order_ids:
            A_order = np.zeros((len(order_ids), n_vars), dtype=np.float64)
            oid_to_row = {int(oid): row for (row, oid) in enumerate(order_ids)}
            for (col, traj) in enumerate(trajectories):
                for oid in traj.get('served_order_ids', []):
                    A_order[oid_to_row[int(oid)], col] = 1.0
            constraints.append(LinearConstraint(A_order, -np.inf * np.ones(len(order_ids)), np.ones(len(order_ids))))
            num_rows += len(order_ids)
        station_ids = sorted((int(sid) for sid in getattr(env, 'station_data', {}).keys()))
        if station_ids:
            rows = [(sid, h) for sid in station_ids for h in range(self.rh_horizon)]
            A_occ = np.zeros((len(rows), n_vars), dtype=np.float64)
            A_power = np.zeros((len(rows), n_vars), dtype=np.float64)
            ub_occ = np.zeros(len(rows), dtype=np.float64)
            ub_power = np.zeros(len(rows), dtype=np.float64)
            ports = max(1, int(getattr(env.scfg, 'ports_per_station', 1)))
            for (row, (sid, h)) in enumerate(rows):
                queue = list(getattr(env, 'station_data', {}).get(int(sid), {}).get('queue', []))
                base_occ = min(len(queue), ports)
                P_cap = float(getattr(env, 'station_data', {}).get(int(sid), {}).get('P_cs_max', getattr(env.scfg, 'P_cs_max', 0.0)))
                base_power = float(base_occ) * self._fixed_charge_power(env, int(sid))
                ub_occ[row] = max(0.0, float(ports - base_occ))
                ub_power[row] = max(0.0, float(P_cap - base_power))
                key = (int(sid), int(h))
                for (col, traj) in enumerate(trajectories):
                    A_occ[row, col] = float(traj.get('station_occupancy', {}).get(key, 0.0))
                    A_power[row, col] = float(traj.get('charging_power', {}).get(key, 0.0))
            constraints.append(LinearConstraint(A_occ, -np.inf * np.ones(len(rows)), ub_occ))
            constraints.append(LinearConstraint(A_power, -np.inf * np.ones(len(rows)), ub_power))
            num_rows += 2 * len(rows)
        return (constraints, int(num_rows))

    def _decode_trajectory_solution(self, trajectories: List[Dict[str, Any]], x: np.ndarray, agent_ids: List[int], candidate_map: Dict[int, List[Dict[str, Any]]]) -> Dict[int, Dict[str, Any]]:
        joint_actions: Dict[int, Dict[str, Any]] = {}
        for (idx, val) in enumerate(x):
            if float(val) > 0.5:
                traj = trajectories[idx]
                joint_actions[int(traj['vid'])] = dict(traj.get('first_action', {'type': 'idle', 'target': None, 'rank': 0}))
        for vid in [int(v) for v in agent_ids]:
            if vid in joint_actions:
                continue
            choices = [(idx, float(x[idx])) for (idx, tr) in enumerate(trajectories) if int(tr['vid']) == vid]
            if choices:
                best_idx = max(choices, key=lambda item: item[1])[0]
                joint_actions[vid] = dict(trajectories[best_idx].get('first_action', _idle(candidate_map.get(vid, []))))
            else:
                joint_actions[vid] = _idle(candidate_map.get(vid, []))
        return joint_actions

    def _build_records(self, env, agent_ids: List[int], candidate_map: Dict[int, List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], List[float], List[float]]:
        records: List[Dict[str, Any]] = []
        lb: List[float] = []
        ub: List[float] = []
        threshold = self._effective_soc_threshold(env)
        for vid in [int(v) for v in agent_ids]:
            actions = list(candidate_map.get(vid, []))
            if not actions:
                actions = [{'type': 'idle', 'target': None, 'rank': 0}]
            v = env.veh[int(vid)]
            if bool(v.get('locked', False)) and (not any((a.get('type') == 'noop' for a in actions))):
                actions = [{'type': 'noop', 'target': None, 'rank': 0}] + actions
            start = len(records)
            for (k, action) in enumerate(actions):
                typ = action.get('type', 'idle')
                order_id = action.get('order_id', None) if typ == 'order' else None
                forbidden = self._is_forbidden(env, vid, action, threshold)
                score = self._action_score(env, vid, action)
                if not np.isfinite(score):
                    forbidden = True
                    score = -1000000000.0
                records.append({'vid': int(vid), 'action_index': int(k), 'action': action, 'score': float(score), 'order_id': order_id, 'is_forbidden': bool(forbidden)})
                lb.append(0.0)
                ub.append(0.0 if forbidden else 1.0)
            end = len(records)
            if not any((ub[i] > 0.5 for i in range(start, end))):
                fallback_idx = None
                for i in range(start, end):
                    if records[i]['action'].get('type') in ('idle', 'noop'):
                        fallback_idx = i
                        break
                if fallback_idx is None:
                    fallback_idx = start
                records[fallback_idx]['is_forbidden'] = False
                records[fallback_idx]['score'] = max(float(records[fallback_idx]['score']), -float(self.w_idle))
                ub[fallback_idx] = 1.0
        return (records, lb, ub)

    def _is_forbidden(self, env, vid: int, action: Dict[str, Any], threshold: float) -> bool:
        typ = action.get('type', 'idle')
        v = env.veh[int(vid)]
        if bool(v.get('locked', False)):
            return typ != 'noop'
        if _vehicle_soc(env, int(vid)) <= float(threshold) and typ in ('order', 'reloc'):
            return True
        if typ in ('order', 'reloc') and self._route_energy_infeasible(env, vid, action):
            return True
        return False

    def _route_energy_infeasible(self, env, vid: int, action: Dict[str, Any]) -> bool:
        try:
            typ = action.get('type', 'idle')
            v = env.veh[int(vid)]
            current_node = int(v['node'])
            if typ == 'order':
                pickup = action.get('pickup_node', action.get('target', None))
                drop = action.get('drop_node', pickup)
                if pickup is None or drop is None:
                    return False
                e_total = self._energy_estimate(env, current_node, int(pickup))
                e_trip = self._energy_estimate(env, int(pickup), int(drop))
                if e_total is None or e_trip is None:
                    return False
                e_total = float(e_total) + float(e_trip)
            elif typ == 'reloc':
                target = action.get('target', None)
                if target is None:
                    return False
                e_total = self._energy_estimate(env, current_node, int(target))
                if e_total is None:
                    return False
                e_total = float(e_total)
            else:
                return False
            return float(v.get('E', 0.0)) - e_total < float(v.get('E_min', 0.0)) - 1e-09
        except Exception:
            return False

    def _action_score(self, env, vid: int, action: Dict[str, Any]) -> float:
        typ = action.get('type', 'idle')
        if typ == 'order' and action.get('order_id', None) is not None:
            return self._order_score(env, vid, action)
        if typ == 'charge' and action.get('target', None) is not None:
            return self._charge_score(env, vid, action)
        if typ == 'reloc' and action.get('target', None) is not None:
            return self._reloc_score(env, vid, action)
        if typ in ('idle', 'noop'):
            return -float(self.w_idle)
        return -1000000.0

    def _charge_score(self, env, vid: int, action: Dict[str, Any]) -> float:
        try:
            current_node = env.veh[int(vid)].get('node', None)
            sid = _action_station_id(action)
            if sid is None:
                return 0.0
            station = getattr(env, 'station_data', {}).get(int(sid), {})
            station_node = station.get('node', current_node)
            dist = _safe_dist(env, current_node, station_node, default=0.0)
            queue_len = len(station.get('queue', [])) if isinstance(station, dict) else 0
            return -self.w_charge_distance * float(dist) - self.w_queue * float(queue_len)
        except Exception:
            return -1000000.0

    def _reloc_score(self, env, vid: int, action: Dict[str, Any]) -> float:
        try:
            current_node = env.veh[int(vid)].get('node', None)
            target = action.get('target', current_node)
            dist = _safe_dist(env, current_node, target, default=0.0)
            demand_bonus = 0.0
            pending = list(getattr(env, 'pending', []))
            if pending:
                nearest = min((_safe_dist(env, target, o.get('pickup_node', target), default=0.0) for o in pending))
                demand_bonus = 1.0 / (1.0 + max(0.0, float(nearest)))
            return -_cost_per_km(env) * float(dist) + float(demand_bonus)
        except Exception:
            return -1000000.0

    def _build_constraints(self, records: List[Dict[str, Any]], agent_ids: List[int]) -> List[Any]:
        n_vars = len(records)
        constraints: List[Any] = []
        A_vehicle = np.zeros((len(agent_ids), n_vars), dtype=np.float64)
        vid_to_row = {int(vid): row for (row, vid) in enumerate(agent_ids)}
        for (col, rec) in enumerate(records):
            row = vid_to_row.get(int(rec['vid']), None)
            if row is not None:
                A_vehicle[row, col] = 1.0
        constraints.append(LinearConstraint(A_vehicle, np.ones(len(agent_ids)), np.ones(len(agent_ids))))
        order_ids = sorted({int(rec['order_id']) for rec in records if rec.get('order_id', None) is not None})
        if order_ids:
            A_order = np.zeros((len(order_ids), n_vars), dtype=np.float64)
            oid_to_row = {int(oid): row for (row, oid) in enumerate(order_ids)}
            for (col, rec) in enumerate(records):
                oid = rec.get('order_id', None)
                if oid is not None:
                    A_order[oid_to_row[int(oid)], col] = 1.0
            constraints.append(LinearConstraint(A_order, -np.inf * np.ones(len(order_ids)), np.ones(len(order_ids))))
        return constraints

    def _decode_solution(self, records: List[Dict[str, Any]], x: np.ndarray, agent_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        joint_actions: Dict[int, Dict[str, Any]] = {}
        for (idx, val) in enumerate(x):
            if float(val) > 0.5:
                rec = records[idx]
                joint_actions[int(rec['vid'])] = rec['action']
        for vid in [int(v) for v in agent_ids]:
            if vid in joint_actions:
                continue
            choices = [(idx, float(x[idx])) for (idx, rec) in enumerate(records) if int(rec['vid']) == vid]
            if choices:
                best_idx = max(choices, key=lambda item: item[1])[0]
                joint_actions[vid] = records[best_idx]['action']
            else:
                joint_actions[vid] = {'type': 'idle', 'target': None, 'rank': 0}
        return joint_actions

class RollingHorizonBaseline:
    """
    RHO-lite: rolling-horizon greedy assignment heuristic.

    This is a rolling-horizon greedy assignment heuristic, not a MILP solver.
    It replans at every upper-layer dispatch step and executes only the current
    step's joint action.
    """

    def __init__(self, soc_threshold: float=0.3, mid_soc_threshold: float=0.45, w_pickup_time: float=0.05, w_slack_violation: float=5.0, w_queue: float=1.0, w_charge_distance: float=1.0, w_idle: float=0.01):
        self.soc_threshold = float(soc_threshold)
        self.mid_soc_threshold = float(mid_soc_threshold)
        self.w_pickup_time = float(w_pickup_time)
        self.w_slack_violation = float(w_slack_violation)
        self.w_queue = float(w_queue)
        self.w_charge_distance = float(w_charge_distance)
        self.w_idle = float(w_idle)

    def plan(self, env, agent_ids: List[int], candidate_map: Dict[int, List[Dict[str, Any]]]) -> Dict[int, Dict[str, Any]]:
        joint_actions: Dict[int, Dict[str, Any]] = {}
        threshold = self._effective_soc_threshold(env)
        remaining: List[int] = []
        for vid in agent_ids:
            vid_i = int(vid)
            actions = candidate_map.get(vid_i, [])
            v = env.veh[vid_i]
            if bool(v.get('locked', False)):
                joint_actions[vid_i] = _noop()
                continue
            if _vehicle_soc(env, vid_i) <= threshold:
                joint_actions[vid_i] = self._choose_charge(env, vid_i, actions) or self._idle(actions)
                continue
            remaining.append(vid_i)
        triples: List[Tuple[float, int, int, Dict[str, Any]]] = []
        for vid in remaining:
            for action in candidate_map.get(int(vid), []):
                if action.get('type') != 'order' or action.get('order_id', None) is None:
                    continue
                try:
                    oid = int(action['order_id'])
                except Exception:
                    continue
                triples.append((self._order_score(env, vid, action), int(vid), oid, action))
        assigned_vehicles = set(joint_actions.keys())
        assigned_orders = set()
        for (score, vid, oid, action) in sorted(triples, key=lambda x: x[0], reverse=True):
            if not np.isfinite(score):
                continue
            if vid in assigned_vehicles or oid in assigned_orders:
                continue
            joint_actions[vid] = action
            assigned_vehicles.add(vid)
            assigned_orders.add(oid)
        for vid in remaining:
            if vid in joint_actions:
                continue
            actions = candidate_map.get(int(vid), [])
            if _vehicle_soc(env, vid) <= self.mid_soc_threshold:
                charge = self._choose_charge(env, vid, actions)
                if charge is not None:
                    joint_actions[vid] = charge
                    continue
            reloc = self._choose_reloc(env, vid, actions)
            joint_actions[vid] = reloc if reloc is not None else self._idle(actions)
        return joint_actions

    def _effective_soc_threshold(self, env) -> float:
        return float(getattr(env, 'soc_threshold', self.soc_threshold))

    def _order_score(self, env, vid: int, action: Dict[str, Any]) -> float:
        base = RuleBasedPolicy(soc_threshold=self.soc_threshold, mid_soc_threshold=self.mid_soc_threshold, w_pickup_time=self.w_pickup_time, w_slack_violation=self.w_slack_violation, w_queue=self.w_queue)._order_score(env, vid, action)
        if not np.isfinite(base):
            return float(base)
        penalty = self._route_energy_penalty(env, vid, action)
        return float(base - penalty)

    def _route_energy_penalty(self, env, vid: int, action: Dict[str, Any]) -> float:
        try:
            v = env.veh[int(vid)]
            current_node = int(v['node'])
            pickup = action.get('pickup_node', action.get('target', None))
            drop = action.get('drop_node', pickup)
            if pickup is None or drop is None:
                return 0.0
            e_pick = self._energy_estimate(env, current_node, int(pickup))
            e_trip = self._energy_estimate(env, int(pickup), int(drop))
            if e_pick is None or e_trip is None:
                return 0.0
            E_after = float(v.get('E', 0.0)) - float(e_pick) - float(e_trip)
            E_min = float(v.get('E_min', 0.0))
            if E_after < E_min:
                return 1000000.0 + 1000.0 * float(E_min - E_after)
        except Exception:
            return 0.0
        return 0.0

    def _energy_estimate(self, env, src: int, dst: int) -> Optional[float]:
        for name in ('predict_energy_quantile', 'energy_quantile'):
            fn = getattr(env, name, None)
            if fn is None:
                continue
            try:
                return float(fn({'type': 'move', 'src': int(src), 'dst': int(dst)}))
            except Exception:
                pass
        fn = getattr(env, '_energy_nodes', None)
        if fn is not None:
            try:
                return float(fn(int(src), int(dst)))
            except Exception:
                pass
        return None

    def _choose_charge(self, env, vid: int, actions: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        best: Tuple[float, Optional[Dict[str, Any]]] = (-np.inf, None)
        current_node = env.veh[int(vid)].get('node', None)
        for a in actions:
            if a.get('type') != 'charge' or a.get('target', None) is None:
                continue
            sid = _action_station_id(a)
            if sid is None:
                score = 0.0
            else:
                station = getattr(env, 'station_data', {}).get(int(sid), {})
                station_node = station.get('node', current_node)
                dist = _safe_dist(env, current_node, station_node, default=0.0)
                queue_len = len(station.get('queue', [])) if isinstance(station, dict) else 0
                score = -self.w_charge_distance * float(dist) - self.w_queue * float(queue_len)
            if score > best[0]:
                best = (score, a)
        return best[1]

    def _choose_reloc(self, env, vid: int, actions: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return RuleBasedPolicy(soc_threshold=self.soc_threshold, mid_soc_threshold=self.mid_soc_threshold, w_pickup_time=self.w_pickup_time, w_slack_violation=self.w_slack_violation, w_queue=self.w_queue)._choose_reloc(env, vid, actions)

    def _idle(self, actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        return _idle(actions)
