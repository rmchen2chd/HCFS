"""Transactional charging admission and certified plan execution."""
from copy import copy, deepcopy
from math import isfinite
from threading import RLock
from time import perf_counter
import hcfs.charging.planning as opt
from hcfs.charging.strategy import build
from hcfs.charging.certificates import first_step_plan, model_signature, stable_digest, state_mismatch, suffix_verdict
from hcfs.charging.verification import verify_certificate
LOCK = RLock()
NUMERIC = 'binary64-hours-v1'
COUNTS = ('admitted_charging_vehicle_last', 'admitted_charging_vehicle_total', 'deb_admitted_last', 'deb_admitted_total')

class UncertifiedCharging(RuntimeError):
    pass

def fail(message):
    raise UncertifiedCharging(message)

def enabled(env, deb=True):
    return bool(deb and env.r4c2_certified_optimizer and env.station_admission_enabled and env.certificate_maintenance_enabled and env.use_full_horizon_admission)

def initialize(env):
    env._r4c2_epoch = {}
    env.r4c2_audit_outbox = {}
    env.r4c2_metrics = []
    env.r4c2_fault_hook = None
    env.r4c2_solve_budget_sec = 4.0

def hook(env, stage):
    if env.r4c2_fault_hook is not None:
        env.r4c2_fault_hook(stage)

def clock(seconds, dt):
    value = float(seconds)
    if not isfinite(value) or value < 0 or value % dt != 0:
        fail('unaligned station clock')
    return int(value // dt)

def snapshot(env, sid, t):
    """Pure, full ordered committed station view."""
    q = list(env.station_data[sid]['queue'])
    ids = {int(i) for i in q}
    if len(ids) != len(q):
        fail('duplicate committed queue identity')
    registry = {int(i) for (i, v) in env.veh.items() if v.get('station_sid') == sid and v.get('E_tar') is not None}
    if registry != ids:
        fail('station queue/contract registry mismatch')
    rows = []
    ports = int(env.scfg.ports_per_station)
    for vid in q:
        v = env.veh[vid]
        if v.get('station_enter_t') is None or float(v['station_enter_t']) > t or v.get('T_dep') is None or (v.get('mode') != 'at_station'):
            fail('incomplete or future committed contract')
        row = {'id': int(vid), 'E': float(v['E']), 'E_min': float(v['E_min']), 'E_tar': float(v['E_tar']), 'T_dep': float(v['T_dep']), 'T_dep_sched': float(v['T_dep_sched']), 'T_arr': float(v['station_enter_t']), 't_now': float(t), 'batt': {'B': float(v['B']), 's_min': float(env.fcfg.E_min_soc), 's_max': 0.9, 'eta_c': float(env.scfg.eta_c), 'P_c_max': float(env.scfg.P_c_max)}}
        if env.adaptive_deb_enabled:
            row.update(env._station_charge_binding(v))
        rows.append(row)
    return {'vehicles': rows, 'queue_order': q, 'serviceable_vehicle_ids': q[:ports], 'station_params': {'P_cs_max': float(env.station_data[sid]['P_cs_max']), 'n_ports': ports, 'n_serviceable': min(ports, len(q)), 'queue_len': len(q), 'price_buy': float(env.scfg.price_buy), 'price_sell': float(env.scfg.price_sell)}}

def binding(env, sid, t, pack):
    return stable_digest({'station': sid, 'time': float(t), 'epoch': env._r4c2_epoch.get(sid, 0), 'signature': model_signature(env, sid), 'state': pack})

def to_model(pack, sig, t):
    dt = sig['dt_seconds']
    if dt != opt.DT or sig['deb_power_chi'] != opt.CHI:
        fail('unsupported isolated step or DEB coefficient')
    now = clock(t, dt)
    if sig['n_ports'] <= 0 or sig['capacity_kw'] <= 0:
        fail('station resources unavailable')
    fleet = []
    for row in pack['vehicles']:
        b = row['batt']
        if not (isfinite(row['E']) and isfinite(row['E_tar']) and (0 <= row['E_min'] <= row['E'] <= b['B']) and (0 < row['E_tar'] <= b['B'])):
            fail('invalid initial physical energy')
        if row['E'] >= row['E_tar']:
            continue
        op_floor = row.get('E_min_op', row['E_min'])
        arrival = row.get('E_arr', row['E'])
        if not 0 < arrival <= row['E']:
            fail('out-of-domain session state; preserve actual energy')
        if row['E_tar'] > 0.9 * b['B']:
            fail('unfinished target outside isolated DEB domain')
        fleet.append(opt.Vehicle(row['id'], row['E'], row['E_tar'], clock(row['T_dep'], dt), arrival, b['P_c_max'], b['eta_c'], op_floor, b['B'], b['s_max']))
    return opt.Station(now, sig['n_ports'], sig['capacity_kw'], tuple(fleet))

def encode(plan, pack, sig, sid, t, corrections, outcome):
    records = {r['id']: r for r in pack['vehicles']}
    trace = []
    for (before, after, action) in zip(plan.states, plan.states[1:], plan.actions):
        if not before.queue:
            break
        rows = [dict(records[v.id], E=v.energy, t_now=before.now * opt.DT) for v in before.queue]
        surviving = {v.id: v.energy for v in after.queue}
        trace.append({'t_start': before.now * opt.DT, 't_end': after.now * opt.DT, 'before': rows, 'station': dict(pack['station_params'], n_serviceable=min(before.ports, len(rows)), queue_len=len(rows)), 'powers': {str(i): p for (i, p) in action}, 'port_vehicle_ids': [v.id for v in before.queue[:before.ports]], 'energy_after': {str(v.id): surviving.get(v.id, v.target) for v in before.queue}, 'released_ids': [v.id for v in before.queue if v.id not in surviving], 'queue_after_ids': list(surviving)})
    return {'numeric_contract': NUMERIC, 'station_id': sid, 'initial_time_sec': t, 'model_signature': sig, 'model_digest': stable_digest(sig), 'station': pack['station_params'], 'snapshot_digest': stable_digest(pack), 'price_buy': pack['station_params']['price_buy'], 'dt_seconds': sig['dt_seconds'], 'deb_power_chi': sig['deb_power_chi'], 'initial': pack['vehicles'], 'steps': trace, 'corrections': corrections, 'solver_status': outcome, 'initial_released_ids': [r['id'] for r in pack['vehicles'] if r['E'] >= r['E_tar']]}

def candidate_binding(vehicle):
    return stable_digest({key: vehicle.get(key) for key in ('id', 'E', 'B', 'E_min', 'mode', 'node', 'target', 'station_sid', 'station_enter_t')})

def prepare_arrival(env, vid, sid, t, energy):
    started = perf_counter()
    with LOCK:
        if vid not in env.veh or sid not in env.station_data:
            return ({'status': 'INVALID_STATE', 'reason': 'unknown vehicle or station'}, None)
        original = env.veh[vid]
        if any((vid in sd['queue'] for sd in env.station_data.values())) or original.get('mode') not in ('to_station', 'WAITING_FOR_ADMISSION'):
            return ({'status': 'INVALID_STATE', 'reason': 'duplicate or unexpected arrival'}, None)
        if float(original['E']) != float(energy) or float(energy) <= 0:
            return ({'status': 'INVALID_STATE', 'reason': 'arrival energy mismatch or depleted'}, None)
        base = snapshot(env, sid, t)
        tag = binding(env, sid, t, base)
        candidate_before = deepcopy(original)
        shadow = copy(env)
        shadow.veh = dict(env.veh)
        shadow.veh[vid] = deepcopy(original)
        shadow.station_data = {i: dict(sd, queue=list(sd['queue'])) for (i, sd) in env.station_data.items()}
        shadow.debug_t_dep = False
        shadow._enter_station(vid, sid, t_now=t, deb_admitted=True)
        shadow.veh[vid].update(mode='at_station', target=('station', sid), locked=True, waiting_for_admission=None)
        prepared = snapshot(shadow, sid, t)
    (verdict, cert) = build(env, sid, t, prepared, 'admission')
    if cert is not None:
        cert['transaction'] = {'base': tag, 'candidate': vid, 'vehicle': candidate_binding(candidate_before), 'token': stable_digest([tag, vid, t]), 'started': started}
        cert['prepared_digest'] = stable_digest(cert)
    return (verdict, cert)

def deliver_audit(env, token):
    event = env.r4c2_audit_outbox[token]
    if event['delivered']:
        return True
    state = env.certificate_guarantee_state[event['sid']]
    prior_count = env.certificate_counts.get('committed')
    prior_events = len(env.certificate_events)
    try:
        hook(env, 'external_log')
        env._certificate_event('committed', event['sid'], event['time'], token)
    except Exception:
        if prior_count is None:
            env.certificate_counts.pop('committed', None)
        else:
            env.certificate_counts['committed'] = prior_count
        del env.certificate_events[prior_events:]
        return False
    finally:
        env.certificate_guarantee_state[event['sid']] = state
    event['delivered'] = True
    return True

def commit(env, vid, sid, t, cert):
    started = perf_counter()
    tx = cert.get('transaction', {})
    token = tx.get('token')
    if not token or cert.get('numeric_contract') != NUMERIC:
        return 'INVALID_CERTIFICATE'
    with LOCK:
        installed = env.r4c2_audit_outbox.get(token)
        if installed is not None:
            if installed['sid'] != sid or installed['vid'] != vid:
                return 'STALE_STATE'
            return 'COMMITTED_ALREADY' if deliver_audit(env, token) else 'COMMITTED_WITH_PENDING_AUDIT'
        check_cert = {k: v for (k, v) in cert.items() if k != 'prepared_digest'}
        if stable_digest(check_cert) != cert.get('prepared_digest') or tx.get('candidate') != vid:
            return 'INVALID_CERTIFICATE'
        if cert['station_id'] != sid or cert['initial_time_sec'] != t or (not env.t_sec <= t <= env.t_sec + env.tcfg.dt_upper_sec):
            return 'STALE_STATE'
        try:
            current = snapshot(env, sid, t)
        except UncertifiedCharging:
            return 'STALE_STATE'
        old_vehicle = env.veh[vid]
        if binding(env, sid, t, current) != tx['base'] or any((vid in sd['queue'] for sd in env.station_data.values())) or candidate_binding(old_vehicle) != tx['vehicle']:
            return 'STALE_STATE'
        old_station = env.station_data[sid]
        old_holder = env._charging_certificates.get(sid)
        old_epoch = env._r4c2_epoch.get(sid)
        old_version = env._certificate_version
        old_guarantee = env.certificate_guarantee_state[sid]
        counters = [getattr(env, k) for k in COUNTS]
        row = cert['initial'][-1]
        if row['id'] != vid or [r['id'] for r in cert['initial'][:-1]] != current['queue_order']:
            return 'INVALID_CERTIFICATE'
        if verify_certificate(cert)['status'] != 'VALID':
            return 'INVALID_CERTIFICATE'
        try:
            candidate = deepcopy(old_vehicle)
            candidate.update(mode='at_station', target=('station', sid), locked=True, waiting_for_admission=None, station_sid=sid, station_enter_t=t, E_tar=row['E_tar'], T_dep=row['T_dep'], T_dep_sched=row['T_dep_sched'], dep_deadline_checked=False, deb_control_deadline_checked=False, target_departure_checked=False, deb_admitted_session=True)
            if env.adaptive_deb_enabled:
                candidate['charge_arrival_energy'] = row['E_arr']
            hook(env, 'vehicle')
            station_row = dict(old_station, queue=list(old_station['queue']) + [vid])
            hook(env, 'queue')
            ports = station_row['queue'][:env.scfg.ports_per_station]
            if len(ports) != len(set(ports)):
                fail('staged port overlap')
            hook(env, 'ports')
            published = deepcopy(check_cert)
            published.pop('transaction')
            published['version'] = old_version + 1
            hook(env, 'plan')
            holder = {'certificate': published, 'cursor': 0, 'digest': stable_digest(published)}
            hook(env, 'certificate')
            new_epoch = (old_epoch or 0) + 1
            hook(env, 'version')
            event = {'sid': sid, 'vid': vid, 'time': t, 'delivered': False, 'version': old_version + 1}
            hook(env, 'audit_outbox')
            env.veh[vid] = candidate
            env.station_data[sid] = station_row
            env._charging_certificates[sid] = holder
            env._certificate_version = old_version + 1
            env._r4c2_epoch[sid] = new_epoch
            for (key, value) in zip(COUNTS, counters):
                setattr(env, key, value + 1)
            env.r4c2_audit_outbox[token] = event
            env.certificate_guarantee_state[sid] = dict(status='CERTIFIED', reason='admission_published', t_sec=t)
            hook(env, 'publication')
        except Exception:
            env.veh[vid] = old_vehicle
            env.station_data[sid] = old_station
            if old_holder is None:
                env._charging_certificates.pop(sid, None)
            else:
                env._charging_certificates[sid] = old_holder
            if old_epoch is None:
                env._r4c2_epoch.pop(sid, None)
            else:
                env._r4c2_epoch[sid] = old_epoch
            env._certificate_version = old_version
            env.certificate_guarantee_state[sid] = old_guarantee
            for (key, value) in zip(COUNTS, counters):
                setattr(env, key, value)
            env.r4c2_audit_outbox.pop(token, None)
            return 'ROLLED_BACK'
        commit_ms = 1000 * (perf_counter() - started)
        status = 'COMMITTED' if deliver_audit(env, token) else 'COMMITTED_WITH_PENDING_AUDIT'
        env.r4c2_metrics.append(dict(phase='commit', station=sid, commit_ms=commit_ms, status=status, admission_ms=1000 * (perf_counter() - tx['started'])))
        return status

def checked_tail(env, sid, t, pack, holder):
    if holder is None:
        return False
    (cert, cursor) = (holder['certificate'], holder['cursor'])
    if cursor >= len(cert['steps']):
        return False
    expected = cert['steps'][cursor]['before']
    aligned = all((a['T_dep_sched'] == b['T_dep_sched'] and a['T_arr'] == b['T_arr'] for (a, b) in zip(expected, pack['vehicles'])))
    return aligned and cert.get('numeric_contract') == NUMERIC and (cert.get('price_buy') == float(env.scfg.price_buy)) and (stable_digest(cert) == holder['digest']) and (not state_mismatch(cert, cursor, pack, t, model_signature(env, sid))) and (suffix_verdict(cert, cursor)['status'] == 'VALID') and (cursor < len(cert['steps']))

def preflight(env, sid, t, pack, plan):
    ids = pack['queue_order']
    if tuple(plan) != tuple(ids):
        fail('certificate command set or order differs')
    ports = pack['station_params']['n_ports']
    hours = env.tcfg.dt_lower_sec / 3600.0
    total = 0.0
    for (i, row) in enumerate(pack['vehicles']):
        (pc, pd) = plan[row['id']]
        cap = min(env.scfg.P_c_max, (row['E_tar'] - row['E']) / max(1e-09, env.scfg.eta_c * hours)) if i < ports else 0.0
        if not (isfinite(pc) and 0 <= pc <= cap and (pd == 0)):
            fail('certificate not exactly executable')
        total += pc
    if total > env.station_data[sid]['P_cs_max']:
        fail('certificate exceeds actual transformer capacity')

def execute_fine(env, sid, sub, t):
    """Production-style state, optimized certificate only, real apply function."""
    with LOCK:
        try:
            pack = snapshot(env, sid, t)
        except UncertifiedCharging as exc:
            env._charging_certificates.pop(sid, None)
            env._certificate_event('unprotected', sid, t, str(exc))
            raise
        old = env._charging_certificates.get(sid)
        safe_old = checked_tail(env, sid, t, pack, old)
        if safe_old:
            holder = old
            source = 'selected_certificate'
        else:
            (verdict, cert) = build(env, sid, t, pack, 'fine_step_recovery')
            if cert is None:
                env._charging_certificates.pop(sid, None)
                env._certificate_event('unprotected', sid, t, verdict['status'])
                fail(f"no valid charging plan station={sid}, contracts={pack['queue_order']}: {verdict}")
            env._certificate_version += 1
            cert['version'] = env._certificate_version
            holder = {'certificate': cert, 'cursor': 0, 'digest': stable_digest(cert)}
            env._charging_certificates[sid] = holder
            env._certificate_event('reconstructed', sid, t, verdict['reason'])
            source = 'selected_recovery_certificate'
        plan = first_step_plan(holder['certificate'], holder['cursor'])
        try:
            if snapshot(env, sid, t) != pack:
                fail('station changed between solve and apply')
            preflight(env, sid, t, pack, plan)
            actual = env.apply_station_powers(sid, plan, sub, allow_scaling=False, deb_mode=True)
        except Exception:
            env._charging_certificates.pop(sid, None)
            env._certificate_event('execution_failed', sid, t, 'certified_apply_failed')
            raise
        env._r4c2_epoch[sid] = env._r4c2_epoch.get(sid, 0) + 1
        now = t + env.tcfg.dt_lower_sec
        if any((actual.get(i, (0.0, 0.0)) != command for (i, command) in plan.items())) or set(actual) - set(plan):
            env._charging_certificates.pop(sid, None)
            env._certificate_event('post_execution_invalidated', sid, now, 'executed_power_mismatch')
            fail('actual applied power differs from verified certificate')
        tail = dict(holder, cursor=holder['cursor'] + 1)
        observed = snapshot(env, sid, now)
        step = holder['certificate']['steps'][holder['cursor']]
        expected_successor = observed['queue_order'] == step['queue_after_ids'] and all((env.veh[int(i)]['E'] == energy for (i, energy) in step['energy_after'].items())) and all((env.veh[i]['mode'] == 'idle' and env.veh[i]['station_sid'] is None for i in step['released_ids']))
        if not expected_successor:
            env._charging_certificates.pop(sid, None)
            env._certificate_event('post_execution_invalidated', sid, now, 'actual_successor_changed')
        elif tail['cursor'] == len(holder['certificate']['steps']) and (not observed['queue_order']):
            env._charging_certificates.pop(sid, None)
            env._certificate_event('completed', sid, now, 'all_contracts_released')
        elif checked_tail(env, sid, now, observed, tail):
            env._charging_certificates[sid] = tail
            env._certificate_event('shifted', sid, now, 'verified_actual_successor')
        else:
            env._charging_certificates.pop(sid, None)
            env._certificate_event('post_execution_invalidated', sid, now, 'actual_successor_changed')
        env._record_certificate_execution(sid, t, plan, actual, source)
        return actual
