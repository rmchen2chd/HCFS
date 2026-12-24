"""Route-level energy screening and charging recovery."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
SHIELD_CORRECTION_REASONS = ('energy_proxy', 'pickup_deadline', 'post_task_access', 'station_energy', 'station_capacity', 'unspecified')
RCSC_OUTCOMES = ('normal', 'fallback_reserved', 'fallback_basic', 'fallback_emergency', 'fallback_idle')
PHYSICAL_ENERGY_FLOOR_KWH = 0.0

def rcsc_energy_margins(energy: float, need: float, minimum: float, reserve: float) -> Tuple[float, float]:
    basic = float(energy) - float(need) - float(minimum)
    return (basic, basic - float(reserve))

@dataclass
class ShieldConfig:
    """Configuration for the upper-layer safety shield.

    risk_threshold:
        Threshold for the depletion-risk proxy and station-capacity risk.
    time_risk_threshold:
        Threshold for pickup-deadline risk of order-serving actions.
    L_min:
        Kept for compatibility with the original code; the environment passes
        vehicle-specific E_min in veh_state and that value is used by the shield.
    q:
        Kept for compatibility with the paper notation and energy quantile setup.
    extra_post_task_margin_soc, extra_to_station_margin_soc:
        Fixed operational reserves selected by the experiment configuration;
        they are not calibrated residual bounds.
    """
    risk_threshold: float = 0.05
    time_risk_threshold: float = 0.05
    L_min: float = 20.0
    q: float = 0.95
    extra_post_task_margin_soc: float = 0.0
    extra_to_station_margin_soc: float = 0.0

class SafetyShield:
    """Upper-layer two-step safety shield.

    The shield evaluates candidate actions before the policy samples from the
    executable action set.  It supports three main action types:

    - order: current node -> pickup node -> drop-off node;
    - reloc: current node -> relocation target;
    - charge: current node -> selected charging station.

    The configured protocol checks predicted route energy against E - E_min.
    Order and relocation checks include a predicted recovery leg.
    """

    def __init__(self, cfg: ShieldConfig, energy_quantile_fn: Callable, nearest_station_fn: Callable, capacity_risk_fn: Callable, time_quantile_fn: Optional[Callable]=None, order_time_risk_fn: Optional[Callable]=None, emergency_charge_candidates_fn: Optional[Callable]=None):
        self.cfg = cfg
        self.e_q = energy_quantile_fn
        self.nearest_station = nearest_station_fn
        self.cap_risk = capacity_risk_fn
        self.t_q = time_quantile_fn
        self.order_time_risk = order_time_risk_fn
        self.emergency_charge_candidates = emergency_charge_candidates_fn

    def _battery_capacity(self, state: Dict) -> float:
        return float(state.get('B', 100.0))

    def _extra_post_task_margin(self, state: Dict) -> float:
        """Extra margin for order / relocation post-task charging access."""
        return float(self.cfg.extra_post_task_margin_soc) * self._battery_capacity(state)

    def _extra_to_station_margin(self, state: Dict) -> float:
        """Extra margin for direct current-to-station access legs only."""
        return float(self.cfg.extra_to_station_margin_soc) * self._battery_capacity(state)

    def _action_route_energy_and_terminal(self, state: Dict, action: Dict) -> Tuple[float, Optional[int]]:
        """Return conservative route energy and terminal node for one action.

        For order-serving, the terminal node is the drop-off node.  If the
        action does not contain pickup/drop-off fields, the code falls back to
        target for backward compatibility.
        """
        node_now = int(state.get('node', 0))
        typ = action.get('type', 'idle')
        if typ == 'order':
            pickup = action.get('pickup_node', action.get('target'))
            drop = action.get('drop_node', pickup)
            if pickup is None:
                return (0.0, node_now)
            pickup = int(pickup)
            drop = int(drop if drop is not None else pickup)
            e_need = float(self.e_q(state, {'type': 'move', 'src': node_now, 'dst': pickup}))
            if drop != pickup:
                e_need += float(self.e_q(state, {'type': 'move', 'src': pickup, 'dst': drop}))
            return (e_need, drop)
        if typ == 'reloc':
            dst = action.get('target', node_now)
            if dst is None:
                return (0.0, node_now)
            dst = int(dst)
            e_need = float(self.e_q(state, {'type': 'move', 'src': node_now, 'dst': dst}))
            return (e_need, dst)
        if typ == 'charge':
            sid = action.get('target', None)
            e_need = float(self.e_q(state, {'type': 'charge', 'src': node_now, 'target': sid}))
            return (e_need, None)
        return (0.0, node_now)

    def _recovery_energy_to_nearest_station(self, state: Dict, action: Dict, terminal_node: int, action_energy: float) -> Tuple[float, Optional[int]]:
        """Energy from the action terminal to a tentatively admissible station."""
        sid = self.nearest_station(int(terminal_node), state, action, action_energy)
        if sid is None:
            return (float('inf'), None)
        return (float(self.e_q(state, {'type': 'charge', 'src': int(terminal_node), 'target': sid})), int(sid))

    def _depletion_prob_proxy(self, state: Dict, action: Dict) -> float:
        """Proxy of route-level depletion risk for the selected action.

        The five-percent proxy is retained separately from the final strict
        route-energy check.
        """
        E = float(state['E'])
        E_min = float(state['E_min'])
        (e_need, _) = self._action_route_energy_and_terminal(state, action)
        typ = action.get('type', 'idle')
        if typ == 'charge':
            extra = self._extra_to_station_margin(state)
        else:
            extra = self._extra_post_task_margin(state)
        threshold = E_min + extra
        remaining = E - float(e_need)
        if remaining >= threshold:
            return 0.0
        e_def = threshold - remaining
        return max(0.0, e_def / max(1e-09, E_min))

    def _deadline_violation_proxy(self, state: Dict, action: Dict) -> float:
        if action.get('type') != 'order' or self.order_time_risk is None:
            return 0.0
        try:
            return float(self.order_time_risk(state, action))
        except Exception:
            return 0.0

    def _clone_with_slot(self, src_action: Dict, new_action: Dict) -> Dict:
        """Return new_action while preserving the slot index of src_action."""
        out = dict(new_action)
        if '_slot_idx' in src_action:
            out['_slot_idx'] = src_action['_slot_idx']
        return out

    @staticmethod
    def _raw_action_record(action: Dict) -> Dict:
        keys = ('type', 'target', 'order_id', 'pickup_node', 'drop_node', 'rank', '_slot_idx')
        return {key: action[key] for key in keys if key in action}

    def _annotate_fallback(self, src_action: Dict, candidate: Dict, reason: str, outcome: str, level: str, basic_margin: Optional[float]=None, reserved_margin: Optional[float]=None, capacity_proxy: Optional[float]=None, reserve_kwh: Optional[float]=None, emergency_margin: Optional[float]=None, projected_admission: Optional[bool]=None) -> Dict:
        out = self._clone_with_slot(src_action, candidate)
        out.update({'_shield_status': 'corrected', '_shield_reason': reason, '_shield_fallback_level': level, '_shield_source_type': src_action.get('type', ''), '_shield_outcome': outcome, '_shield_original_action': self._raw_action_record(src_action), '_shield_fallback_candidate_slot': candidate.get('_slot_idx'), '_shield_basic_margin_kwh': basic_margin, '_shield_reserved_margin_kwh': reserved_margin, '_shield_capacity_proxy': capacity_proxy, '_shield_operational_reserve_kwh': reserve_kwh, '_shield_emergency_margin_kwh': emergency_margin, '_shield_critical_energy_kwh': PHYSICAL_ENERGY_FLOOR_KWH if outcome in ('fallback_emergency', 'fallback_idle') else None, '_shield_projected_admission': projected_admission, '_shield_low_energy_stop': outcome == 'fallback_idle'})
        return out

    def _choose_safe_charge_fallback(self, veh_state: Dict, full_list: List[Dict], src_action: Dict, reason: str) -> Dict:
        """Choose a station only when the direct charging route passes both checks."""
        E = float(veh_state['E'])
        E_min = float(veh_state['E_min'])
        extra = self._extra_to_station_margin(veh_state)
        charge_actions = [a for a in full_list if a.get('type') == 'charge' and a.get('target', None) is not None]
        safe_candidates: List[Tuple[float, float, float, Dict]] = []
        reachable_candidates: List[Tuple[float, float, Dict]] = []
        for cand in charge_actions:
            (e_need, _) = self._action_route_energy_and_terminal(veh_state, cand)
            e_need = float(e_need)
            cap = float(self.cap_risk(veh_state, cand))
            (route_margin, margin) = rcsc_energy_margins(E, e_need, E_min, extra)
            if route_margin >= 0.0:
                reachable_candidates.append((e_need, cap, cand))
            if margin >= 0.0 and cap <= float(self.cfg.risk_threshold):
                safe_candidates.append((margin, e_need, cap, cand))
        if safe_candidates:
            safe_candidates.sort(key=lambda x: (x[1], x[2], -x[0]))
            (margin, e_need, cap, choice) = safe_candidates[0]
            return self._annotate_fallback(src_action, choice, reason, 'fallback_reserved', 'buffered_charge', basic_margin=rcsc_energy_margins(E, e_need, E_min, extra)[0], reserved_margin=margin, capacity_proxy=cap, reserve_kwh=extra)
        if reachable_candidates:
            reachable_candidates.sort(key=lambda x: (x[0], x[1]))
            (e_need, cap, choice) = reachable_candidates[0]
            return self._annotate_fallback(src_action, choice, reason, 'fallback_basic', 'raw_reachable_charge', basic_margin=rcsc_energy_margins(E, e_need, E_min, extra)[0], reserved_margin=rcsc_energy_margins(E, e_need, E_min, extra)[1], capacity_proxy=cap, reserve_kwh=extra)
        if self.emergency_charge_candidates is not None:
            emergency = []
            for cand in self.emergency_charge_candidates(veh_state):
                (e_need, _) = self._action_route_energy_and_terminal(veh_state, cand)
                e_need = float(e_need)
                margin = E - e_need - PHYSICAL_ENERGY_FLOOR_KWH
                if margin >= 0.0:
                    admission = bool(cand.get('_emergency_projected_admission', False))
                    emergency.append((not admission, e_need, int(cand['target']), margin, cand))
            if emergency:
                emergency.sort(key=lambda item: (item[0], item[1], item[2]))
                (_, e_need, _, margin, choice) = emergency[0]
                return self._annotate_fallback(src_action, choice, reason, 'fallback_emergency', 'physical_reachable_charge', basic_margin=rcsc_energy_margins(E, e_need, E_min, extra)[0], reserved_margin=rcsc_energy_margins(E, e_need, E_min, extra)[1], capacity_proxy=float(self.cap_risk(veh_state, choice)), reserve_kwh=extra, emergency_margin=margin, projected_admission=bool(choice['_emergency_projected_admission']))
        idle_candidates = [a for a in full_list if a.get('type') in ('idle', 'noop')]
        if idle_candidates:
            choice = idle_candidates[-1]
        else:
            choice = {'type': 'noop', 'target': None, 'rank': 0}
        return self._annotate_fallback(src_action, choice, reason, 'fallback_idle', 'idle')

    def filter_and_override(self, veh_state: Dict, full_list: List[Dict]) -> List[Dict]:
        feas: List[Dict] = []
        for a in full_list:
            typ = a.get('type', 'idle')
            if typ in ('idle', 'noop'):
                feas.append({**a, '_shield_outcome': 'normal', '_shield_original_action': self._raw_action_record(a), '_shield_basic_margin_kwh': None, '_shield_reserved_margin_kwh': None, '_shield_capacity_proxy': None})
                continue
            dep = self._depletion_prob_proxy(veh_state, a)
            if dep > float(self.cfg.risk_threshold):
                feas.append(self._choose_safe_charge_fallback(veh_state, full_list, a, 'energy_proxy'))
                continue
            if typ == 'order':
                tard = self._deadline_violation_proxy(veh_state, a)
                if tard > float(self.cfg.time_risk_threshold):
                    feas.append(self._choose_safe_charge_fallback(veh_state, full_list, a, 'pickup_deadline'))
                    continue
            if typ in ('order', 'reloc'):
                E = float(veh_state['E'])
                (e_route, terminal) = self._action_route_energy_and_terminal(veh_state, a)
                if terminal is None:
                    terminal = int(veh_state['node'])
                (e_recovery, recovery_sid) = self._recovery_energy_to_nearest_station(veh_state, a, int(terminal), float(e_route))
                e_need = float(e_route) + float(e_recovery)
                extra = self._extra_post_task_margin(veh_state)
                (basic_margin, reserved_margin) = rcsc_energy_margins(E, e_need, float(veh_state['E_min']), extra)
                if reserved_margin < 0.0:
                    feas.append(self._choose_safe_charge_fallback(veh_state, full_list, a, 'post_task_access'))
                    continue
                feas.append({**a, '_shield_status': 'accepted', '_shield_outcome': 'normal', '_shield_original_action': self._raw_action_record(a), '_shield_basic_margin_kwh': basic_margin, '_shield_reserved_margin_kwh': reserved_margin, '_shield_capacity_proxy': None, '_shield_operational_reserve_kwh': extra, '_shield_recovery_sid': recovery_sid, '_shield_predicted_route_kwh': float(e_route), '_shield_predicted_recovery_kwh': float(e_recovery)})
                continue
            if typ == 'charge':
                E = float(veh_state['E'])
                E_min = float(veh_state['E_min'])
                extra = self._extra_to_station_margin(veh_state)
                (e_to_station, _) = self._action_route_energy_and_terminal(veh_state, a)
                (basic_margin, reserved_margin) = rcsc_energy_margins(E, float(e_to_station), E_min, extra)
                if reserved_margin < 0.0:
                    feas.append(self._choose_safe_charge_fallback(veh_state, full_list, a, 'station_energy'))
                    continue
                cap = float(self.cap_risk(veh_state, a))
                if cap > float(self.cfg.risk_threshold):
                    feas.append(self._choose_safe_charge_fallback(veh_state, full_list, a, 'station_capacity'))
                    continue
                feas.append({**a, '_shield_status': 'accepted', '_shield_outcome': 'normal', '_shield_original_action': self._raw_action_record(a), '_shield_basic_margin_kwh': basic_margin, '_shield_reserved_margin_kwh': reserved_margin, '_shield_capacity_proxy': cap, '_shield_operational_reserve_kwh': extra, '_shield_predicted_route_kwh': float(e_to_station)})
                continue
            feas.append(a)
        return feas
