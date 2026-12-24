"""Operational continuation value from training demand statistics."""
import math

def aligned(seconds, dt=120.0):
    return math.ceil(max(0.0, seconds) / dt) * dt

class ContinuationValue:

    def __init__(self, env, p, profile):
        self.env = env
        self.p = p
        self.profile = profile
        self.cache = {}
        if profile['training_dates'] != 20:
            raise ValueError('Wrong continuation model')

    def forecast(self, node, t):
        key = (int(node), float(t))
        if key in self.cache:
            return self.cache[key]
        count = road = fare = loaded_time = pickd = pickt = 0.0
        for (h, b) in enumerate(self.profile['hours']):
            fraction = max(0.0, min(3600.0, (h + 1) * 3600 - max(h * 3600.0, t))) / 3600.0
            n = b['requests_per_day'] * fraction
            if not n:
                continue
            pd = pt = 0.0
            for (k, prob) in b['pickup_probability'].items():
                pd += prob * float(self.env._dist_nodes(int(node), int(k)))
                pt += prob * max(120.0, aligned(float(self.env._time_nodes(int(node), int(k)))))
            count += n
            road += n * b['mean_loaded_road_km']
            fare += n * b['mean_fare_km']
            loaded_time += n * b['mean_loaded_sec']
            pickd += n * pd
            pickt += n * pt
        if count <= 0:
            out = dict(requests=0.0, road_km=0.0, fare_km=0.0, cycle_sec=0.0)
        else:
            out = dict(requests=count / len(self.env.veh), road_km=(road + pickd) / count, fare_km=fare / count, cycle_sec=(loaded_time + pickt) / count)
        self.cache[key] = out
        return out

    def continuation(self, node, E, Emin, t):
        if t >= 86400:
            return dict(value_usd=0.0, expected_jobs=0.0, capacity_jobs=0.0)
        f = self.forecast(node, t)
        energy = self.p.rate * f['road_km']
        if f['requests'] <= 0 or energy <= 0 or f['cycle_sec'] <= 0:
            return dict(value_usd=0.0, expected_jobs=f['requests'], capacity_jobs=0.0)
        margin = float(self.env.dcfg.reward_per_km) * f['fare_km'] - float(self.env.fcfg.cost_per_km) * f['road_km']
        jobs = max(0.0, min(f['requests'], max(0.0, E - Emin) / energy, (86400 - t) / f['cycle_sec']))
        return dict(value_usd=max(0.0, margin) * jobs, expected_jobs=f['requests'], capacity_jobs=jobs, mean_net_margin_usd=margin, scope='Equal-share forecast; battery-only continuation without another recharge; no guarantee/Q-critic claim')

    def charge_prediction(self, v, sid, arrival, Earr):
        env = self.env
        ports = int(env.scfg.ports_per_station)
        power = float(env._fixed_no_deb_per_port_power(sid))
        eta = float(env.scfg.eta_c)
        if ports <= 0 or power <= 0 or eta <= 0:
            raise ValueError('Unsupported fixed FCFS resources')
        workloads = [float(env.t_sec)] * ports
        for vid in env.station_data[sid]['queue']:
            if int(vid) == int(v['id']):
                continue
            q = env.veh[int(vid)]
            target = q.get('E_tar')
            if target is None:
                target = min(float(q['B']), max(float(q['E']), float(env.scfg.target_soc) * float(q['B'])))
            pc = q.get('fixed_charge_power')
            pc = power if pc is None else min(power, float(pc))
            if pc <= 0:
                raise ValueError('Nonpositive queued charging power')
            duration = aligned(max(0.0, float(target) - float(q['E'])) / eta / pc * 3600, float(env.tcfg.dt_lower_sec))
            i = min(range(ports), key=lambda i: (workloads[i], i))
            workloads[i] += duration
        start = max(arrival, min(workloads))
        target = min(float(v['B']), max(Earr, float(env.scfg.target_soc) * float(v['B'])))
        duration = aligned(max(0.0, target - Earr) / eta / power * 3600, float(env.tcfg.dt_lower_sec))
        end = start + duration
        actual_charge = max(0.0, min(target - Earr, max(0.0, 86400 - start) * power * eta / 3600))
        return dict(end_sec=min(86400.0, end), post_energy_kwh=Earr + actual_charge, grid_kwh=actual_charge / eta, wait_sec=max(0.0, start - arrival), planned_finish_sec=end, power_kw=power)

    def evaluate(self, v, a):
        env = self.env
        t = float(env.t_sec)
        node = int(v['node'])
        E = float(v['E'])
        floor = float(v['E_min'])
        typ = a['type']
        base = self.continuation(node, E, floor, t)
        distance = 0.0
        revenue = charge_cost = 0.0
        extra = {}
        if typ in ('idle', 'noop'):
            end = t + float(env.tcfg.dt_upper_sec)
            post = E
            dest = node
        elif typ == 'order':
            order = next((o for o in env.pending if int(o['id']) == int(a['order_id'])), None)
            if order is None:
                return dict(eligible=False, reason='order_unavailable', utility_usd=None)
            pickup = int(a['pickup_node'])
            dest = int(a['drop_node'])
            pickup_sec = max(120.0, aligned(float(env._time_nodes(node, pickup))))
            trip_sec = max(120.0, aligned(float(env._time_nodes(pickup, dest))))
            if t + pickup_sec > float(order['pickup_deadline']) or t + pickup_sec + trip_sec > 86400:
                return dict(eligible=False, reason='known_deadline_or_day_end', utility_usd=None)
            distance = float(env._dist_nodes(node, pickup)) + float(env._dist_nodes(pickup, dest))
            revenue = float(env._order_trip_dist_km(order)) * float(env.dcfg.reward_per_km)
            end = t + pickup_sec + trip_sec
            post = E - self.p.rate * distance
        elif typ == 'reloc':
            dest = int(a['target'])
            distance = float(env._dist_nodes(node, dest))
            end = t + max(120.0, aligned(float(env._time_nodes(node, dest))))
            post = E - self.p.rate * distance
            if end > 86400:
                return dict(eligible=False, reason='beyond_day', utility_usd=None)
        elif typ == 'charge':
            sid = int(a['target'])
            dest = int(env.station_data[sid]['node'])
            distance = float(env._dist_nodes(node, dest))
            arrival = t + max(120.0, aligned(float(env._time_nodes(node, dest))))
            post_arr = E - self.p.rate * distance
            if arrival > 86400 or post_arr < 0:
                return dict(eligible=False, reason='no_physical_time_or_energy', utility_usd=None)
            extra = self.charge_prediction(v, sid, arrival, post_arr)
            end = extra['end_sec']
            post = extra['post_energy_kwh']
            charge_cost = extra['grid_kwh'] * float(env.scfg.price_buy)
        else:
            raise ValueError('Unknown action ' + str(typ))
        travel_cost = float(env.fcfg.cost_per_km) * distance
        future = self.continuation(dest, post, floor, end)
        utility = revenue - travel_cost - charge_cost + future['value_usd'] - base['value_usd']
        if not math.isfinite(utility):
            raise ValueError('Nonfinite economic utility')
        return dict(eligible=True, reason='economic_model', utility_usd=utility, revenue_usd=revenue, travel_cost_usd=travel_cost, charging_cost_usd=charge_cost, continuation_after=future, continuation_before=base, predicted_end_sec=end, predicted_post_energy_kwh=post, **extra)
