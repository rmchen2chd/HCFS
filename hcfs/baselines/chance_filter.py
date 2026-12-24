"""Chance-constrained action filtering with Basic recovery."""
from copy import deepcopy
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import csv, json, math
import numpy as np
from hcfs.energy.chance_model import Parameters, moments, budget
RISK = 0.05
LEG_RISK = 0.025
TOL = 1e-09

def identity(a):
    return [a['type'], a.get('order_id') if a['type'] == 'order' else a.get('target')]

def vehicle_state(env, vid):
    """Safety checks use the full vehicle state, never the get_obs() summary."""
    state = dict(env.veh[vid])
    vid = int(vid)
    if 'id' in state and int(state['id']) != vid:
        raise ValueError('Vehicle mapping key/state id mismatch')
    state['id'] = vid
    return state

def plain_action(a):
    return {k: deepcopy(a[k]) for k in ('type', 'target', 'order_id', 'pickup_node', 'drop_node', 'rank', '_slot_idx') if k in a}

def parameters(path=None, scene='sioux'):
    scene = 'sioux' if scene == 'siouxfalls' else scene
    stream = StringIO(CHANCE_PARAMETERS_CSV.lstrip('\ufeff')) if path is None else Path(path).open(encoding='utf-8-sig')
    with stream:
        row = next((row for row in csv.DictReader(stream) if row['scene'] == scene))
    return Parameters(float(row['fit_rate']), float(row['fit_sigma']))

def leg(env, src, dst):
    d = float(env._dist_nodes(int(src), int(dst)))
    t = float(env._time_nodes(int(src), int(dst)))
    if d > 0 and t <= 1e-09:
        t = d * 1000 / max(1e-09, float(env.speed_mps))
    return dict(src=int(src), dst=int(dst), distance_km=d, freeflow_sec=t)

def task_legs(env, v, a):
    if a['type'] == 'order':
        return ([leg(env, v['node'], a['pickup_node']), leg(env, a['pickup_node'], a['drop_node'])], int(a['drop_node']))
    if a['type'] == 'reloc':
        return ([leg(env, v['node'], a['target'])], int(a['target']))
    raise ValueError('Not a service or repositioning task')

def ledger(legs, p):
    (mu, var) = moments(legs, p)
    return dict(mean_kwh=mu, variance_kwh2=var, budget_kwh=budget(legs, p, LEG_RISK), risk=LEG_RISK, legs=legs)

class ChanceConstraintFilter:

    def __init__(self, env, query, native_shield, p):
        self.env = env
        self.q = query
        self.native = native_shield
        self.p = p
        self.cache = {}

    def ordered_stations(self, node):
        return sorted(self.q.station_data, key=lambda sid: (self.q._dist_nodes(int(node), self.q.station_data[sid]['node']), int(sid)))

    def qualification(self, v, sid, E_arr, travel):
        arrival = math.ceil((float(self.q.t_sec) + travel) / self.q.tcfg.dt_upper_sec) * self.q.tcfg.dt_upper_sec
        key = (int(v['id']), int(sid), float(E_arr), float(arrival))
        if key not in self.cache:
            self.cache[key] = bool(self.q.station_admission_feasible(int(v['id']), int(sid), t_arr=arrival, E_arr=float(E_arr)))
        return (self.cache[key], arrival)

    def travel(self, src, dst):
        return float(self.q.predict_time_quantile(dict(type='move', src=int(src), dst=int(dst))))

    def direct(self, v, sid):
        if sid not in self.q.station_data:
            return dict(feasible=False, reason='unknown_station')
        station = int(self.q.station_data[sid]['node'])
        c = ledger([leg(self.q, v['node'], station)], self.p)
        margin = float(v['E']) - float(v['E_min']) - c['budget_kwh']
        out = dict(feasible=False, reason='station_energy', task=None, access=c, station=int(sid), required_kwh=c['budget_kwh'], margin_kwh=margin)
        if margin < -TOL:
            return out
        (ok, arrival) = self.qualification(v, sid, float(v['E']) - c['budget_kwh'], self.travel(v['node'], station))
        out.update(feasible=ok, reason='pass' if ok else 'station_qualification', arrival_sec=arrival)
        return out

    def check(self, v, a):
        typ = a['type']
        if typ in ('idle', 'noop'):
            return dict(feasible=True, reason='non_travel', task=None, access=None, required_kwh=0.0)
        if typ == 'charge':
            return self.direct(v, int(a['target']))
        if typ not in ('order', 'reloc'):
            raise ValueError('Unknown action type: ' + str(typ))
        (legs, end) = task_legs(self.q, v, a)
        t = ledger(legs, self.p)
        available = float(v['E']) - float(v['E_min'])
        out = dict(feasible=False, reason='task_energy', task=t, access=None, required_kwh=t['budget_kwh'], margin_kwh=available - t['budget_kwh'], station=None)
        if t['budget_kwh'] > available + TOL:
            return out
        task_time = sum((self.travel(x['src'], x['dst']) for x in legs))
        attempts = []
        for sid in self.ordered_stations(end):
            sn = int(self.q.station_data[sid]['node'])
            c = ledger([leg(self.q, end, sn)], self.p)
            need = t['budget_kwh'] + c['budget_kwh']
            residual = float(self.q.route_residual_margin(v['node'], end)) + float(self.q.route_residual_margin(end, sn))
            if residual != 0.0:
                raise ValueError('Nonzero residual requires an explicit protocol review')
            if need > available + TOL:
                attempts.append(dict(station=int(sid), reason='cumulative_energy', required_kwh=need))
                continue
            (ok, arrival) = self.qualification(v, sid, float(v['E']) - need, task_time + self.travel(end, sn))
            attempts.append(dict(station=int(sid), reason='pass' if ok else 'station_qualification', required_kwh=need))
            if ok:
                return dict(feasible=True, reason='pass', task=t, access=c, required_kwh=need, margin_kwh=available - need, station=int(sid), arrival_sec=arrival, attempts=attempts)
        out.update(reason='no_qualified_access_station', attempts=attempts)
        return out

    def tag(self, v, a, proof, kind):
        out = plain_action(a)
        out['_ccfb'] = dict(kind=kind, checked_vehicle_id=int(v['id']), checked_t_sec=float(self.env.t_sec), checked_node=int(v['node']), checked_energy_kwh=float(v['E']), checked_identity=identity(out), proof=deepcopy(proof))
        return out

    def recover(self, v, proposed):
        for sid in self.ordered_stations(v['node']):
            proof = self.direct(v, int(sid))
            if proof['feasible']:
                a = dict(type='charge', target=int(sid), rank=0, _slot_idx=proposed.get('_slot_idx', 9))
                return self.tag(v, a, proof, 'basic')
        options = []
        for a in self.native.emergency_charge_candidates(v):
            (need, _) = self.native._action_route_energy_and_terminal(v, a)
            need = float(need)
            margin = float(v['E']) - need
            if math.isfinite(need) and margin >= 0.0:
                options.append((not bool(a.get('_emergency_projected_admission', False)), need, int(a['target']), margin, a))
        if options:
            (_, need, sid, margin, a) = min(options, key=lambda z: z[:3])
            out = dict(type='charge', target=sid, rank=0, _slot_idx=proposed.get('_slot_idx', 9))
            return self.tag(v, out, dict(feasible=True, reason='native_emergency', required_kwh=need, physical_floor_kwh=0.0, margin_kwh=margin, budget_kind='unchanged native emergency q=.95', projected_admission=bool(a.get('_emergency_projected_admission', False))), 'emergency')
        return self.tag(v, dict(type='idle', target=None, rank=0, _slot_idx=proposed.get('_slot_idx', 9)), dict(feasible=True, reason='no_physically_reachable_charge', required_kwh=0.0), 'critical_idle')

    def transform(self, v, a):
        proof = self.check(v, a)
        return (self.tag(v, a, proof, 'proposed') if proof['feasible'] else self.recover(v, a), proof)

    def verify(self, v, a):
        tag = a.get('_ccfb')
        assert tag and tag['checked_vehicle_id'] == int(v['id']) and (tag['checked_identity'] == identity(a)) and (tag['checked_t_sec'] == float(self.env.t_sec))
        assert tag['checked_node'] == int(v['node']) and tag['checked_energy_kwh'] == float(v['E']) and tag['proof']['feasible']
        if tag['kind'] == 'emergency':
            assert a['type'] == 'charge' and tag['proof']['margin_kwh'] >= 0.0 and self.env._emergency_station_hardware_available(int(a['target']))
        elif a['type'] in ('order', 'reloc', 'charge'):
            assert tag['proof']['required_kwh'] <= float(v['E']) - float(v['E_min']) + TOL

class ChanceConstraintSession:

    def __init__(self, env, p, logroot, clock, resolve_conflicts):
        self.env = env
        self.p = p
        self.logroot = Path(logroot)
        self.clock = clock
        self.resolve = resolve_conflicts
        self.day = 0
        self.pending = {}
        self.step_index = 0
        self.filter = None
        self.raw = {}
        self.counts = Counter()
        self.hour = []
        self.timing = []
        self.detail_counts = Counter()
        self.started = {}
        self.examples = []
        self._install()

    def _install(self):
        env = self.env
        reset = env.reset
        step = env.step
        start = env._start_route_audit
        end = env._end_route_audit
        enter = env._enter_station
        release = env._release_ready_station_vehicles

        def resetting(*a, **kw):
            result = reset(*a, **kw)
            assert env.soc_threshold_flag and env.soc_threshold == 0.2
            self.day += 1
            self.step_index = 0
            self.pending = {}
            self.raw = {}
            self.filter = None
            self.counts = Counter()
            self.hour = []
            self.timing = []
            self.detail_counts = Counter()
            self.examples = []
            self.started = {}
            self.folder = self.logroot / f'episode_{self.day:02}'
            self.folder.mkdir(parents=True, exist_ok=False)
            return result

        def starting(v, a, order=None):
            result = start(v, a, order=order)
            self.started[int(v['id'])] = identity(a)
            audit = v['route_audit']
            tag = a.get('_ccfb')
            if tag:
                proof = tag['proof']
                route = proof.get('task') if a['type'] in ('order', 'reloc') else proof.get('access')
                audit['ccfb_budget_kwh'] = route['budget_kwh'] if route else proof['required_kwh']
                audit['ccfb_kind'] = tag['kind']
                if tag['kind'] == 'emergency':
                    audit['rcsc_outcome'] = 'fallback_emergency'
            return result

        def ending(v, status):
            audit = v.get('route_audit') or {}
            if 'ccfb_budget_kwh' in audit:
                if audit.get('counted') and status == 'completed' and (not audit.get('rerouted')):
                    prefix = 'emergency' if audit['ccfb_kind'] == 'emergency' else 'normal'
                    self.counts[prefix + '_ccf_route_checks'] += 1
                    self.counts[prefix + '_ccf_route_exceedances'] += int(audit['actual_kwh'] > audit['ccfb_budget_kwh'] + 1e-09)
                else:
                    self.counts['ccf_route_noncomparable_closures'] += 1
            return end(v, status)

        def entering(vid, sid, **kw):
            result = enter(vid, sid, **kw)
            if sid in env.station_data:
                env.veh[int(vid)]['charge_arrival_energy'] = float(env.veh[int(vid)]['E'])
            return result

        def releasing(sid, t_now, **kw):
            released = release(sid, t_now, **kw)
            for vid in released:
                env.veh[int(vid)].pop('charge_arrival_energy', None)
            return released

        def stepping(actions, deb_flag):
            assert not deb_flag and (not env.adaptive_deb_enabled) and (not env.station_admission_enabled) and (not env.require_rcsc_screening) and env.soc_threshold_flag and (env.soc_threshold == 0.2)
            with self.clock.region('final_ccf_guard'):
                for vid in env.get_agents():
                    if not env.veh[vid]['locked']:
                        self.filter.verify(vehicle_state(env, vid), actions[vid])
                        if actions[vid]['_ccfb']['kind'] == 'critical_idle':
                            env.veh[vid]['low_energy_emergency_stop'] = True
            self.started = {}
            result = step(actions, deb_flag)
            self.record(result, actions)
            return result
        env.reset = resetting
        env.step = stepping
        env._start_route_audit = starting
        env._end_route_audit = ending
        env._enter_station = entering
        env._release_ready_station_vehicles = releasing
        env._pilot_e28 = self

    def collect(self, ctx, model, mode):
        from hcfs.environment.screened import ScreenedEnvironment
        from hcfs.training.observations import feasible_mask_slots, build_obs_aug, assert_sampled_slot
        if mode != 'value':
            self.clock.reset()
            self.pending = {}
            self.raw = {}
        with self.clock.region('dispatch_ccf') if mode != 'value' else nullcontext():
            native = ScreenedEnvironment.build_shield(self.env)
            query = native._rcsc_query_state
            f = ChanceConstraintFilter(self.env, query, native, self.p)
            if mode != 'value':
                self.filter = f
            actions = {}
            rows = []
            trace = []
            for vid in self.env.get_agents():
                (obs, v, g) = self.env.get_obs(vid)
                choices = self.env.get_candidate_actions(vid, None, False, admission_flag=False)
                mask = feasible_mask_slots(self.env, choices)
                obs = build_obs_aug(self.env, obs, v, mask)
                learn = mode != 'value' and (not v['locked'])
                if learn:
                    assert len(choices) == 10 and np.all(mask == 1), 'No route safety mask is allowed before sampling'
                    v = vehicle_state(self.env, vid)
                    (slot, packet) = model.act(obs, g, mask_slots=mask, greedy=mode == 'greedy')
                    proposed = choices[slot]
                    assert_sampled_slot(self.env, proposed, slot)
                    (executed, proof) = f.transform(v, proposed)
                    self.raw[vid] = choices
                    origin = 'legacy_SOC_threshold' if proposed['type'] == 'charge' and slot < self.env.slots.K_orders + self.env.slots.R_reloc else 'native_slot'
                    self.pending[vid] = dict(vehicle_id=int(vid), step=self.step_index + 1, t_sec=float(self.env.t_sec), SOC=float(v['E']) / float(v['B']), E_kwh=float(v['E']), Emin_kwh=float(v['E_min']), low_SOC=bool(float(v['E']) <= float(v['E_min']) + 0.05 * float(v['B'])), actor_slot=int(slot), actor_logp=float(packet['logp']), actor_probability=float(math.exp(packet['logp'])), proposed=identity(proposed), candidate_origin=origin, initial_check=proof, pre_rematch=identity(executed), initial_recovery_kind=executed['_ccfb']['kind'], rematched=False)
                    action = executed
                    trace.append(dict(vehicle_id=vid, candidates=choices))
                else:
                    (vr, vc) = model.value(obs, g)
                    packet = dict(logp=0.0, v_r=vr, v_c=vc)
                    slot = 9
                    action = dict(type='noop', target=None, rank=0)
                actions[vid] = action
                rows.append((obs, g, slot, packet['logp'], mask, float(learn), packet['v_r'], packet['v_c']))
            columns = ('o_t', 'g_t', 'a_t', 'logp_t', 'mask_t', 'learn_t', 'vr_t', 'vc_t')
            vals = {k: np.asarray(col, np.float32) for (k, col) in zip(columns, zip(*rows, strict=True), strict=True)}
            assert all((np.isfinite(v).all() for v in vals.values()))
        return (actions, vals, trace)

    def rematch(self, actions):
        with self.clock.region('rematch_ccf'):
            claimed = set()
            losers = set()
            for vid in self.env.get_agents():
                a = actions[vid]
                if a['type'] == 'order':
                    if a['order_id'] in claimed:
                        losers.add(vid)
                    claimed.add(a['order_id'])
            trace = []
            for vid in self.env.get_agents():
                approved = []
                if vid in losers:
                    for a in self.raw[vid]:
                        if a['type'] == 'order':
                            state = vehicle_state(self.env, vid)
                            proof = self.filter.check(state, a)
                            if proof['feasible']:
                                tagged = self.filter.tag(state, a, proof, 'rematch')
                                tagged['_shield_status'] = 'accepted'
                                approved.append(tagged)
                trace.append(dict(vehicle_id=vid, candidates=approved))
            (duplicates, changes) = self.resolve(self.env.get_agents(), self.env.pending, self.env.t_sec, actions, trace)
            for (vid, a) in changes.items():
                a = deepcopy(a)
                a.pop('_shield_status', None)
                (final, proof) = self.filter.transform(vehicle_state(self.env, vid), a)
                actions[vid] = final
                row = self.pending[vid]
                row['rematched'] = True
                row['post_rematch_check'] = proof
            self.counts['duplicate_claims'] += duplicates
            self.counts['rematch_changes'] += len(changes)
        return (duplicates, len(changes))

    def record(self, result, actions):
        (info, rewards, costs, done) = result
        self.step_index += 1
        self.counts['steps'] += 1
        self.counts['completed_orders'] += int(self.env.served_last_step())
        self.counts['physical_depletions'] += int(self.env.physical_deplete_last)
        self.counts['physical_overdraw_segments'] += int(info['energy_prediction_audit']['overdraw_segments'])
        self.counts['grid_kwh'] += float(info['energy']['grid_buy_kwh'])
        for (vid, row) in self.pending.items():
            a = actions[vid]
            kind = a['_ccfb']['kind']
            actual = self.started.get(vid, ['idle', None])
            row.update(final=identity(a), final_check=a['_ccfb']['proof'], final_recovery_kind=kind, actual_started=actual)
            self.counts['actor_decisions'] += 1
            self.counts['proposed_' + row['proposed'][0]] += 1
            self.counts['ccf_rejections'] += int(not row['initial_check']['feasible'])
            self.counts['final_' + a['type']] += 1
            self.counts['actual_' + actual[0]] += 1
            self.counts[kind + '_decisions'] += 1
            self.counts['low_SOC_idle'] += int(row['low_SOC'] and actual[0] == 'idle')
            self.counts['low_SOC_decisions'] += int(row['low_SOC'])
            self.counts['active_charging'] += int(a['type'] == 'charge' and kind == 'proposed' and (row['candidate_origin'] == 'native_slot'))
            self.counts['legacy_SOC_charging'] += int(a['type'] == 'charge' and kind == 'proposed' and (row['candidate_origin'] == 'legacy_SOC_threshold'))
            self.counts['recovery_charging'] += int(a['type'] == 'charge' and kind in ('basic', 'emergency'))
            category = 'recovery' if kind != 'proposed' else 'rematch' if row['rematched'] else 'low_idle' if row['low_SOC'] and actual[0] == 'idle' else 'other'
            if self.detail_counts[category] < 64:
                self.examples.append(deepcopy(row))
                self.detail_counts[category] += 1
        soc = sum((float(v['E']) / float(v['B']) for v in self.env.veh.values())) / len(self.env.veh)
        online = sum(self.clock.values.values()) / 1000000.0
        row = dict(step=self.step_index, time_h=float(self.env.t_sec) / 3600, completed=int(self.env.served_last_step()), mean_SOC=soc, grid_kwh=float(info['energy']['grid_buy_kwh']), actor_decisions=len(self.pending), basic=sum((a.get('_ccfb', {}).get('kind') == 'basic' for a in actions.values())), emergency=sum((a.get('_ccfb', {}).get('kind') == 'emergency' for a in actions.values())), low_SOC_idle=sum((r['low_SOC'] and self.started.get(vid, ['idle'])[0] == 'idle' for (vid, r) in self.pending.items())), online_ms=online, cold=int(self.step_index <= 10))
        self.timing.append(row)
        self.hour.append(row)
        if self.step_index % 30 == 0:
            h = dict(hour=self.step_index // 30, completed=sum((r['completed'] for r in self.hour)), mean_SOC=sum((r['mean_SOC'] for r in self.hour)) / len(self.hour), end_hour_SOC=soc, grid_kwh=sum((r['grid_kwh'] for r in self.hour)))
            self._csv('hourly.csv', h)
            self.hour = []
        self._csv('controls.csv', row)
        if done:
            assert self.step_index == 720
            with (self.folder / 'statistics.json').open('x') as f:
                json.dump(dict(status='COMPLETED', counts=dict(self.counts), detail_examples=len(self.examples), budget_scope='CCF route checks only completed non-rerouted routes; original native q=.95 segment diagnostics retained separately', normal_risk=RISK, task_risk=LEG_RISK, access_risk=LEG_RISK), f, indent=2)
            with (self.folder / 'decision_examples.jsonl').open('x') as f:
                for e in self.examples:
                    f.write(json.dumps(e, allow_nan=False) + '\n')

    def _csv(self, name, row):
        path = self.folder / name
        exists = path.exists()
        with path.open('a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if not exists:
                w.writeheader()
            w.writerow(row)

def install(entry, env, p, logroot, clock, resolve):
    session = ChanceConstraintSession(env, p, logroot, clock, resolve)

    def collect(ctx, environment, model, *, mode):
        assert environment is env
        return session.collect(ctx, model, mode)
    entry.collect = collect
    return session
from io import StringIO
from hcfs.baselines.parameters import CHANCE_PARAMETERS_CSV
