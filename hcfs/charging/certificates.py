"""Charging-plan identity, state and control consistency checks."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from typing import Any
from hcfs.charging.verification import materialize_trajectory, verify_certificate
STATE_TOL = 0.0
POWER_TOL = 0.0

def stable_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()

def model_signature(env: Any, sid: int) -> dict:
    scfg = env.scfg
    signature = {'dt_seconds': int(env.tcfg.dt_lower_sec), 'station_id': int(sid), 'capacity_kw': float(env.station_data[int(sid)]['P_cs_max']), 'n_ports': int(scfg.ports_per_station), 'vehicle_pmax_kw': float(scfg.P_c_max), 'eta_c': float(scfg.eta_c), 'deb_power_chi': float(getattr(scfg, 'deb_power_chi', 0.8)), 'extra_buffer_kappa': float(getattr(scfg, 'deb_extra_buffer_kappa', 0.2)), 'proactive_to_target': bool(getattr(scfg, 'deb_proactive_to_target', True)), 'release_rule': 'exact_target_before_and_after_fine_step', 'port_rule': 'fcfs_prefix'}
    if bool(getattr(env, 'adaptive_deb_enabled', False)):
        signature['adaptive_deb_floor'] = 'min(operational_min,session_arrival_energy)'
    return signature

def construct_candidate(scheduler: Any, vehicles: list, station: Any, sid: int, signature: dict) -> tuple[dict, dict | None]:
    trace: dict = {}
    try:
        accepted = scheduler.check_horizon_feasible(vehicles, station, trace_out=trace)
        if not accepted:
            return ({'status': 'INCOMPLETE', 'reason': 'admission_simulation_rejected', 'admission_report': dict(scheduler.last_feasibility_report)}, None)
        cert = materialize_trajectory(trace)
        cert['station_id'] = int(sid)
        cert['model_signature'] = copy.deepcopy(signature)
        cert['model_digest'] = stable_digest(signature)
        verdict = verify_certificate(cert)
        return (verdict, cert if verdict['status'] == 'VALID' else None)
    except Exception as exc:
        return ({'status': 'ERROR', 'reason': 'candidate_construction_error', 'detail': repr(exc)}, None)

def _same_float(a: Any, b: Any, tolerance: float=STATE_TOL) -> bool:
    return math.isfinite(float(a)) and math.isfinite(float(b)) and (abs(float(a) - float(b)) <= tolerance)

def state_mismatch(cert: dict, cursor: int, snapshot: dict, physical_time: float, signature: dict, *, initial: bool=False) -> str | None:
    if cert.get('model_signature') != signature or cert.get('model_digest') != stable_digest(signature):
        return 'model_signature_mismatch'
    if int(cert.get('station_id', -1)) != int(signature['station_id']):
        return 'station_id_mismatch'
    if int(cert['station']['n_ports']) != int(signature['n_ports']) or not _same_float(cert['station']['P_cs_max'], signature['capacity_kw'], POWER_TOL):
        return 'certificate_resource_mismatch'
    steps = cert['steps']
    if cursor < 0 or cursor > len(steps):
        return 'cursor_out_of_range'
    expected = cert['initial'] if initial else steps[cursor]['before'] if cursor < len(steps) else []
    observed = snapshot['vehicles']
    if [int(v['id']) for v in expected] != [int(v['id']) for v in observed]:
        return 'queue_order_mismatch'
    if 'queue_order' in snapshot and list(map(int, snapshot['queue_order'])) != [int(v['id']) for v in observed]:
        return 'snapshot_queue_order_mismatch'
    if not initial and cursor < len(steps) and (not _same_float(steps[cursor]['t_start'], physical_time)):
        return 'certificate_time_mismatch'
    params = snapshot['station_params']
    if int(params['n_ports']) != int(signature['n_ports']) or not _same_float(params['P_cs_max'], signature['capacity_kw'], POWER_TOL):
        return 'station_resource_mismatch'
    serviceable = [int(v['id']) for v in observed[:int(signature['n_ports'])]]
    if int(params.get('n_serviceable', len(serviceable))) != len(serviceable) or ('serviceable_vehicle_ids' in snapshot and list(map(int, snapshot['serviceable_vehicle_ids'])) != serviceable):
        return 'port_assignment_mismatch'
    for (wanted, actual) in zip(expected, observed):
        vid = int(wanted['id'])
        for field in ('E', 'E_min', 'E_tar', 'T_dep'):
            if not _same_float(wanted[field], actual[field]):
                return f'vehicle_{vid}_{field}_mismatch'
        if 'adaptive_deb_floor' in signature:
            for field in ('E_min_op', 'E_arr'):
                if field not in wanted or field not in actual or (not _same_float(wanted[field], actual[field])):
                    return f'vehicle_{vid}_{field}_mismatch'
            if wanted.get('charge_mode') != actual.get('charge_mode'):
                return f'vehicle_{vid}_charge_mode_mismatch'
            if float(actual['E_min']) != min(float(actual['E_min_op']), float(actual['E_arr'])):
                return f'vehicle_{vid}_adaptive_floor_mismatch'
        if not _same_float(wanted['t_now'], physical_time):
            return f'vehicle_{vid}_certificate_time_mismatch'
        if not _same_float(actual['t_now'], physical_time):
            return f'vehicle_{vid}_observed_time_mismatch'
        for field in ('B', 's_min', 's_max', 'eta_c', 'P_c_max'):
            if not _same_float(wanted['batt'][field], actual['batt'][field]):
                return f'vehicle_{vid}_{field}_parameter_mismatch'
    return None

def first_step_plan(cert: dict, cursor: int) -> dict[int, tuple[float, float]]:
    return {int(vid): (float(power), 0.0) for (vid, power) in cert['steps'][cursor]['powers'].items()}

def control_mismatch(cert: dict, cursor: int, control: dict) -> str | None:
    expected = first_step_plan(cert, cursor)
    if set(expected) != set(map(int, control)):
        return 'control_vehicle_set_mismatch'
    for (vid, (power, _)) in expected.items():
        actual = control[int(vid)]
        if not _same_float(actual[0], power, POWER_TOL) or not _same_float(actual[1], 0.0, POWER_TOL):
            return f'vehicle_{vid}_control_mismatch'
    return None

def suffix_verdict(cert: dict, next_cursor: int) -> dict:
    if next_cursor >= len(cert['steps']):
        return {'status': 'VALID', 'reason': 'all_certified_vehicles_released'}
    suffix = copy.deepcopy(cert)
    suffix['initial'] = copy.deepcopy(cert['steps'][next_cursor]['before'])
    suffix['steps'] = copy.deepcopy(cert['steps'][next_cursor:])
    suffix.pop('initial_released_ids', None)
    return verify_certificate(suffix)
