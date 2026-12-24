"""Independent full-horizon charging-plan verification."""
from __future__ import annotations
import copy
import json
import math
from dataclasses import asdict
from typing import Any, Dict, List
POWER_TOL = 0.0
ENERGY_TOL = 0.0
TIME_TOL = 1e-08

def _vehicle(row: Dict[str, Any]) -> Dict[str, Any]:
    batt = row['batt']
    out = {'id': int(row['id']), 'E': float(row['E']), 'E_min': float(row.get('E_min', batt.s_min * batt.B)), 'E_tar': float(row['E_tar']), 'T_dep': float(row['T_dep']), 't_now': float(row['t_now']), 'batt': asdict(batt), 'P_c_max': float(row.get('P_c_max', batt.P_c_max))}
    for field in ('E_min_op', 'E_arr', 'charge_mode'):
        if field in row:
            out[field] = row[field]
    return out

def _station(station: Any) -> Dict[str, Any]:
    return asdict(station)

def _result(status: str, reason: str, step: int | None=None, vehicle_id: int | None=None, **details: Any) -> Dict[str, Any]:
    return {'status': status, 'reason': reason, 'step': step, 'vehicle_id': vehicle_id, **details}

def verify_certificate(cert: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute a captured trajectory, without reading the simulator verdict."""
    try:
        initial = cert['initial']
        station = cert['station']
        steps = cert['steps']
        dt = float(cert['dt_seconds'])
        chi = float(cert['deb_power_chi'])
        exact_execution = cert.get('numeric_contract') == 'binary64-hours-v1'
        hours = dt / 3600.0
        if not math.isfinite(dt) or dt <= 0 or (not math.isfinite(chi)) or (chi < 0):
            return _result('ERROR', 'bad_control_parameters')
        cap = float(station['P_cs_max'])
        ports = int(station['n_ports'])
        if cap < 0 or ports <= 0:
            return _result('ERROR', 'bad_station_capacity')
        rows = [copy.deepcopy(v) for v in initial]
        adaptive = 'adaptive_deb_floor' in cert.get('model_signature', {})
        ids = [int(v['id']) for v in rows]
        if len(ids) != len(set(ids)):
            return _result('ERROR', 'duplicate_vehicle_id')
        if any((not math.isfinite(float(v['E'])) for v in rows)):
            return _result('ERROR', 'nonfinite_initial_energy')
        if not rows:
            return _result('VALID', 'empty_queue', verified_steps=0)
        t0 = min((float(v['t_now']) for v in rows))
        if any((abs(float(v['t_now']) - t0) > TIME_TOL for v in rows)):
            return _result('INVALID', 'mixed_initial_times')
        for v in rows:
            if adaptive:
                if not all((field in v for field in ('E_min_op', 'E_arr', 'charge_mode'))):
                    return _result('INCOMPLETE', 'missing_adaptive_mode_binding', vehicle_id=int(v['id']))
                op_min = float(v['E_min_op'])
                arrival = float(v['E_arr'])
                if not all(map(math.isfinite, (op_min, arrival))) or op_min < 0 or arrival < 0:
                    return _result('ERROR', 'invalid_adaptive_mode_binding', vehicle_id=int(v['id']))
                if float(v['E_min']) != min(op_min, arrival):
                    return _result('INVALID', 'adaptive_floor_mismatch', vehicle_id=int(v['id']))
                mode = 'RECOVERY' if 0 < arrival < op_min else 'NORMAL'
                if arrival == 0 and op_min > 0:
                    return _result('INVALID', 'physical_zero_recovery_unsupported', vehicle_id=int(v['id']))
                if v['charge_mode'] != mode:
                    return _result('INVALID', 'adaptive_mode_mismatch', vehicle_id=int(v['id']))
            if float(v['E']) < float(v['E_min']) - ENERGY_TOL:
                return _result('INVALID', 'below_minimum_energy', vehicle_id=int(v['id']))
            if float(v['E_tar']) > float(v['batt']['B']) + ENERGY_TOL:
                return _result('INVALID', 'target_exceeds_battery', vehicle_id=int(v['id']))
            if float(v['E']) < float(v['E_tar']):
                grid = (float(v['T_dep']) - t0) / dt
                if grid < -TIME_TOL or abs(grid - round(grid)) > TIME_TOL:
                    return _result('INVALID', 'deadline_off_fine_grid', vehicle_id=int(v['id']))
        initial_released = [int(v['id']) for v in rows if float(v['E']) >= float(v['E_tar'])]
        if 'initial_released_ids' in cert and list(map(int, cert['initial_released_ids'])) != initial_released:
            return _result('INVALID', 'initial_release_mismatch')
        queue = [v for v in rows if float(v['E']) < float(v['E_tar'])]
        if not queue:
            return _result('VALID', 'all_initially_ready', verified_steps=0)
        if not steps:
            return _result('INCOMPLETE', 'no_control_trace')
        t = t0
        for (h, event) in enumerate(steps):
            if abs(float(event['t_start']) - t) > TIME_TOL:
                return _result('INVALID', 'step_time_mismatch', h)
            observed = event['before']
            if [int(v['id']) for v in observed] != [int(v['id']) for v in queue]:
                return _result('INVALID', 'queue_order_mismatch', h)
            station_step = event['station']
            if int(station_step['n_ports']) != ports or abs(float(station_step['P_cs_max']) - cap) > POWER_TOL or int(station_step['n_serviceable']) != min(ports, len(queue)):
                return _result('INVALID', 'station_state_mismatch', h)
            for (actual, expected) in zip(observed, queue):
                vid = int(expected['id'])
                for field in ('E', 'E_min', 'E_tar', 'T_dep'):
                    if abs(float(actual[field]) - float(expected[field])) > ENERGY_TOL:
                        return _result('INVALID', 'vehicle_state_mismatch:' + field, h, vid)
                if adaptive:
                    for field in ('E_min_op', 'E_arr'):
                        if field not in actual or float(actual[field]) != float(expected[field]):
                            return _result('INVALID', 'vehicle_state_mismatch:' + field, h, vid)
                    if actual.get('charge_mode') != expected.get('charge_mode'):
                        return _result('INVALID', 'vehicle_state_mismatch:charge_mode', h, vid)
                if abs(float(actual['t_now']) - t) > TIME_TOL:
                    return _result('INVALID', 'vehicle_time_mismatch', h, vid)
                if actual['batt'] != expected['batt']:
                    return _result('INVALID', 'battery_params_mismatch', h, vid)
            plan = event.get('powers')
            if plan is None:
                return _result('INCOMPLETE', 'missing_power_allocation', h)
            if set(map(int, plan)) != {int(v['id']) for v in queue}:
                return _result('INCOMPLETE', 'missing_vehicle_power', h)
            active_ids = {int(v['id']) for v in queue[:ports]}
            if 'port_vehicle_ids' in event and list(map(int, event['port_vehicle_ids'])) != [int(v['id']) for v in queue[:ports]]:
                return _result('INVALID', 'port_assignment_mismatch', h)
            total = 0.0
            next_queue: List[Dict[str, Any]] = []
            computed_after: Dict[str, float] = {}
            computed_released: List[int] = []
            for v in queue:
                vid = int(v['id'])
                power = float(plan[str(vid)])
                batt = v['batt']
                e0 = float(v['E'])
                target = float(v['E_tar'])
                deadline = float(v['T_dep'])
                pmax = float(batt['P_c_max'])
                eta = float(batt['eta_c'])
                if not all(map(math.isfinite, (power, pmax, eta, e0, target, deadline))):
                    return _result('ERROR', 'nonfinite_plan_value', h, vid)
                if power < -POWER_TOL or power > pmax + POWER_TOL:
                    return _result('INVALID', 'vehicle_power_limit', h, vid, power_kw=power)
                if vid not in active_ids and abs(power) > POWER_TOL:
                    return _result('INVALID', 'power_without_port', h, vid)
                p_to_target = max(0.0, (target - e0) / max(1e-09, eta * hours if exact_execution else eta * dt / 3600.0))
                if power > p_to_target + POWER_TOL:
                    return _result('INVALID', 'power_exceeds_executable_target_cap', h, vid, power_kw=power, executable_cap_kw=p_to_target)
                total += max(0.0, power)
                if t >= deadline - TIME_TOL and e0 < target:
                    return _result('INVALID', 'deadline_already_missed', h, vid, deficit_kwh=target - e0)
                delta = eta * power * hours if exact_execution else eta * power * dt / 3600.0
                e1 = min(target, max(0.0, min(float(batt['B']), e0 + delta))) if exact_execution else min(target, e0 + delta)
                computed_after[str(vid)] = e1
                peff = min(pmax, chi * cap / ports)
                remaining = max(0.0, deadline - (t + dt))
                need = eta * max(1e-09, peff) * (remaining / 3600.0) if exact_execution else eta * peff * max(0.0, deadline - t - dt) / 3600.0
                low = max(float(v['E_min']), target - need)
                if t + dt >= deadline - TIME_TOL:
                    low = max(low, target)
                low = min(max(low, 0.0), float(batt['B']))
                high = min(float(batt['s_max']) * float(batt['B']), max(target, low, e0))
                high = min(max(high, low), float(batt['B']))
                if e1 < low - ENERGY_TOL or e1 > high + ENERGY_TOL:
                    return _result('INVALID', 'deb_next_energy_boundary', h, vid, predicted_energy_kwh=e1, low_kwh=low, high_kwh=high)
                if e1 < float(v['E_min']) - ENERGY_TOL or e1 > float(batt['B']) + ENERGY_TOL:
                    return _result('INVALID', 'battery_energy_limit', h, vid)
                if t + dt >= deadline - TIME_TOL and e1 < target:
                    return _result('INVALID', 'strict_departure_deficit', h, vid, deficit_kwh=target - e1)
                if e1 < target:
                    updated = copy.deepcopy(v)
                    updated['E'] = e1
                    updated['t_now'] = t + dt
                    next_queue.append(updated)
                else:
                    computed_released.append(vid)
            if total > cap + POWER_TOL:
                return _result('INVALID', 'transformer_power_limit', h, total_kw=total)
            if 'energy_after' in event:
                if set(event['energy_after']) != set(computed_after):
                    return _result('INCOMPLETE', 'missing_post_energy', h)
                for (vid, energy) in computed_after.items():
                    if abs(float(event['energy_after'][vid]) - energy) > ENERGY_TOL:
                        return _result('INVALID', 'post_energy_mismatch', h, int(vid))
            if 'released_ids' in event and list(map(int, event['released_ids'])) != computed_released:
                return _result('INVALID', 'release_event_mismatch', h)
            if 'queue_after_ids' in event and list(map(int, event['queue_after_ids'])) != [int(v['id']) for v in next_queue]:
                return _result('INVALID', 'next_queue_mismatch', h)
            queue = next_queue
            t += dt
            if not queue and h != len(steps) - 1:
                return _result('INVALID', 'controls_after_all_released', h)
        if queue:
            return _result('INCOMPLETE', 'unfinished_vehicles', len(steps), unfinished=[int(v['id']) for v in queue], latest_deadline_sec=max((float(v['T_dep']) for v in queue)))
        return _result('VALID', 'all_hard_constraints_checked', verified_steps=len(steps), plan_end_sec=t, latest_deadline_sec=max((float(v['T_dep']) for v in rows)))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return _result('ERROR', 'malformed_certificate', detail=str(exc))

def materialize_trajectory(cert: Dict[str, Any]) -> Dict[str, Any]:
    """Expose state updates implied by captured controls; never invent power."""
    materialized = copy.deepcopy(cert)
    dt = float(materialized['dt_seconds'])
    materialized['trajectory_origin'] = 'reconstructed_from_captured_controls'
    materialized['initial_released_ids'] = [int(v['id']) for v in materialized['initial'] if float(v['E']) >= float(v['E_tar'])]
    for event in materialized['steps']:
        if 'powers' not in event:
            break
        rows = event['before']
        n_ports = int(event['station']['n_ports'])
        event['port_vehicle_ids'] = [int(v['id']) for v in rows[:n_ports]]
        event['t_end'] = float(event['t_start']) + dt
        after = {}
        released = []
        queue_after = []
        for v in rows:
            vid = int(v['id'])
            power = float(event['powers'][str(vid)])
            e_next = min(float(v['E_tar']), float(v['E']) + float(v['batt']['eta_c']) * power * dt / 3600.0)
            after[str(vid)] = e_next
            if e_next >= float(v['E_tar']):
                released.append(vid)
            else:
                queue_after.append(vid)
        event['energy_after'] = after
        event['released_ids'] = released
        event['queue_after_ids'] = queue_after
    return materialized

def certificate_size_bytes(cert: Dict[str, Any]) -> int:
    return len(json.dumps(cert, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('utf-8'))
