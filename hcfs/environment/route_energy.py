"""Route-energy settlement and observed energy-cost channel."""
from dataclasses import dataclass
from math import fsum, isfinite
from hcfs.environment.recorded import RecordedEnvironment

@dataclass(frozen=True)
class RouteSettlement:
    vehicle_id: int
    route_id: int
    part: int
    outcome: str
    status: str
    right_censored: bool
    start_energy_kwh: float
    min_energy_kwh: float
    operating_floor_kwh: float
    capacity_kwh: float
    cost: float

@dataclass
class ActiveRoute:
    part: int
    outcome: str
    initial_energy: float
    minimum: float
    floor: float
    capacity: float

class RouteEnergyLedger:
    """Keep an independent minimum for each moving route in the current day."""

    def __init__(self):
        self.active = {}
        self.part = {}
        self.redirect_outcome = {}
        self.last_closed = {}
        self.pending = []

    def movement(self, vehicle_id, route_id, outcome, before, after, floor, capacity):
        if not all(map(isfinite, (before, after, floor, capacity))) or not (0.0 <= after <= before <= capacity and 0.0 <= floor <= capacity and (capacity > 0.0)):
            raise ValueError('invalid actual route energy')
        if route_id <= self.last_closed.get(vehicle_id, -1):
            raise ValueError('movement on a closed route')
        key = (vehicle_id, route_id)
        entry = self.active.get(key)
        if entry is None:
            part = self.part.get(key, 0)
            entry = ActiveRoute(part, self.redirect_outcome.get(key, outcome), before, after, floor, capacity)
            self.active[key] = entry
        elif entry.floor != floor or entry.capacity != capacity:
            raise ValueError('operating floor or capacity changed mid-route')
        else:
            entry.minimum = min(entry.minimum, before, after)

    def _settle(self, key, status):
        entry = self.active.pop(key, None)
        if entry is not None:
            self.pending.append(RouteSettlement(*key, entry.part, entry.outcome, status, status == 'censored_episode_end', entry.initial_energy, entry.minimum, entry.floor, entry.capacity, max(0.0, entry.floor - entry.minimum) / entry.capacity))

    def redirect(self, vehicle_id, route_id, outcome):
        if route_id <= self.last_closed.get(vehicle_id, -1):
            raise ValueError('redirect on a closed route')
        key = (vehicle_id, route_id)
        self._settle(key, 'redirected_to_new_station')
        self.part[key] = self.part.get(key, 0) + 1
        self.redirect_outcome[key] = outcome

    def close(self, vehicle_id, route_id, status):
        key = (vehicle_id, route_id)
        self._settle(key, status)
        self.last_closed[vehicle_id] = max(route_id, self.last_closed.get(vehicle_id, -1))
        self.part.pop(key, None)
        self.redirect_outcome.pop(key, None)

    def drain(self, fleet_size, *, terminal=False):
        if fleet_size <= 0:
            raise ValueError('invalid fixed fleet size')
        if terminal and (self.active or self.part):
            raise ValueError('day end did not close every observed route')
        (events, self.pending) = (tuple(self.pending), [])
        return (fsum((event.cost for event in events)) / fleet_size, events)

class RouteEnergyEnvironment(RecordedEnvironment):
    """Both arms may record JC4 without changing the native three-cost return."""

    def __init__(self, **kwargs):
        self.jc4 = RouteEnergyLedger()
        super().__init__(**kwargs)

    def reset(self):
        super().reset()
        self.jc4 = RouteEnergyLedger()

    def _record_route_movement(self, v, e_before, moved, e_consume, predicted_segment, mode):
        super()._record_route_movement(v, e_before, moved, e_consume, predicted_segment, mode)
        audit = v['route_audit']
        self.jc4.movement(v['id'], audit['route_id'], audit['rcsc_outcome'], float(e_before), float(v['E']), float(v['E_min']), float(v['B']))

    def _end_route_audit(self, v, status):
        audit = v.get('route_audit')
        super()._end_route_audit(v, status)
        if audit is not None:
            self.jc4.close(v['id'], audit['route_id'], status)

    def _resolve_station_arrival(self, vid, sid, **kwargs):
        result = super()._resolve_station_arrival(vid, sid, **kwargs)
        last = self.rcsc_reroute_records_last[-1] if self.rcsc_reroute_records_last else None
        if last is not None and last['rerouted'] and (last['vehicle_id'] == vid) and (last['t_sec'] == kwargs['step_end_t']) and (last['rejected_station_sid'] == sid):
            self.jc4.redirect(vid, last['origin_route_id'], last['final_execution'])
        return result

    def step(self, joint_actions, deb_flag):
        (info, rewards, costs, done) = super().step(joint_actions, deb_flag)
        (cost, events) = self.jc4.drain(self.fcfg.N, terminal=done)
        return ({**info, 'JC4': cost, 'jc4_route_settlements': events}, rewards, costs, done)
