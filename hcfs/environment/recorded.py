"""Environment backed by recorded demand and energy inputs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
from hcfs.environment.cost_channels import MODES, select_cost
from hcfs.data.integrity import canonical, digest, initial_hashes, write_new_json
from hcfs.environment.simulator import FleetEnvironment
VERSION = 'E13/frozen-physical-leg-coarse-event/1'

def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda : stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def event_noise(key, coarse, vid, event, sigma):
    value = hashlib.sha256(bytes.fromhex(key) + canonical([coarse, vid, *event])).digest()
    local = np.random.Generator(np.random.PCG64(int.from_bytes(value[:16], 'big')))
    return float(local.normal(0.0, sigma))

def load_days(root, manifest, phase, seed):
    windows = manifest['windows'][phase][str(seed)]
    days = []
    for (index, item) in enumerate(windows, 1):
        path = root / item['file']
        if sha(path) != item['sha256']:
            raise ValueError(f'frozen input changed: {path}')
        day = json.loads(path.read_text())
        if (day['day'], day['seed'], day['phase']) != (index, seed, phase):
            raise ValueError('incorrect day binding')
        if len(day['demand']) != 721 or digest(day['demand']) != item['demand_sha256']:
            raise ValueError('incomplete or modified demand')
        if digest(day['energy']) != item['energy_sha256'] or day['energy']['version'] != VERSION:
            raise ValueError('incorrect energy stream binding')
        days.append(day)
    return days

class RecordedEnvironment(FleetEnvironment):
    paired_inputs_version = VERSION

    def __init__(self, *, days, mode, evidence, initialize_registry, **kwargs):
        self._frozen_days = days
        self._frozen_day = days[0]
        self._frozen_index = -1
        self._frozen_done = False
        self._frozen_phase = days[0]['phase']
        self._frozen_dir = Path(evidence)
        self._init_registry = Path(initialize_registry)
        self._e12_initial_learning_hash = None
        self.jc3_mode = mode
        self.jc3_log_name = MODES[mode][1]
        self._frozen_dir.mkdir(exist_ok=False)
        super().__init__(**kwargs)
        self._check_initial()
        if self.costs.d3_cap != MODES[mode][2]:
            raise ValueError('wrong JC3 budget')

    def _place_stations(self):
        self.station_data = {int(k): deepcopy(v) for (k, v) in self._frozen_day['stations'].items()}
        self.stations_idx = [v['node'] for v in self.station_data.values()]

    def _initial_vehicles(self):
        return {int(k): deepcopy(v) for (k, v) in self._frozen_day['vehicles'].items()}

    def _generate_orders(self, dt):
        index = self._demand_call_idx
        row = self._frozen_day['demand'][index]
        if int(dt) != 120 or int(self.t_sec) != row['t_sec'] or index * 120 != row['t_sec']:
            raise ValueError('demand called at wrong physical boundary')
        orders = deepcopy(row['orders'])
        for order in orders:
            if order['id'] != self.order_id:
                raise ValueError('demand order ID differs')
            self.pending.append(order)
            self._record_generated_order_dist(order)
            self.order_id += 1
        self.arrivaled_last = row['arrivaled']
        self.avg_order_length = row['average_length_km']
        self._demand_call_idx += 1
        return orders

    def _check_initial(self):
        actual = initial_hashes(self.veh, self.station_data, self.pending, self.active)
        if actual != self._frozen_day['initial_hashes']:
            raise ValueError(f'initial-state mismatch: {actual}')
        return actual

    def reset(self):
        if self._frozen_index >= 0 and (not self._frozen_done):
            raise RuntimeError('attempted to reset an incomplete frozen day')
        index = self._frozen_index + 1
        if index >= len(self._frozen_days):
            raise RuntimeError('authorized day limit exceeded')
        self._frozen_index = index
        self._frozen_day = self._frozen_days[index]
        self._frozen_done = False
        if self._frozen_phase == 'training' and index == 0:
            actual = self._e12_initial_learning_hash
            if not actual:
                raise RuntimeError('missing initial Actor/Critic/Adam hash')
            if self._init_registry.exists():
                if json.loads(self._init_registry.read_text())['sha256'] != actual:
                    raise RuntimeError('paired Actor/Critic/Adam initialization mismatch')
            else:
                write_new_json(self._init_registry, {'sha256': actual, 'seed': self.tcfg.seed})
        super().reset()
        record = {'day': index + 1, 'phase': self._frozen_phase, 'seed': self.tcfg.seed, 'jc3_mode': self.jc3_mode, **self._check_initial(), 'demand_sha256': digest(self._frozen_day['demand']), 'energy_sha256': digest(self._frozen_day['energy'])}
        if self._frozen_phase == 'training':
            record['initial_learning_state_hash'] = self._e12_initial_learning_hash
        write_new_json(self._frozen_dir / f'initial_{index + 1:02}.json', record)

    def _energy_noise_draw(self, vid, event=None):
        if event is None or self._frozen_index < 0 or self._frozen_done:
            raise RuntimeError('energy draw without a live physical event')
        return event_noise(self._frozen_day['energy']['root_key'], self.t_sec // 120, vid, event, self.e_sigma)

    def step(self, joint_actions, deb_flag):
        if self._frozen_index < 0 or self._frozen_done or (not 0 <= self.t_sec < 86400):
            raise RuntimeError('transition outside authorized day')
        (info, rewards, costs, done) = super().step(joint_actions, deb_flag)
        (info, costs) = select_cost(self.jc3_mode, info, costs)
        if self._frozen_phase == 'evaluation':
            slots = self._step_wait_tracker.slots
            if set(slots) != {0, 1}:
                raise ValueError('missing raw evaluation fine state')
            row = [{'sub': i, 'off': sorted(s['off']), 'stations': {k: [sorted(q), sorted(p)] for (k, (q, p)) in s['stations'].items()}} for (i, s) in sorted(slots.items())]
            with (self._frozen_dir / 'fine_wait_states.jsonl').open('a') as stream:
                stream.write(json.dumps({'coarse': self.t_sec // 120 - 1, 'fine': row}, allow_nan=False) + '\n')
        if done:
            if self.t_sec != 86400 or self._demand_call_idx != 721:
                raise ValueError('frozen episode ended before completing the input tape')
            self._frozen_done = True
            write_new_json(self._frozen_dir / f'completed_{self._frozen_index + 1:02}.json', {'demand_batches': self._demand_call_idx, 'steps': self.t_sec // 120, 'certificate_counts': self.certificate_counts, 'strict_target_checks': self.target_departure_check_total, 'strict_target_failures': self.departure_readiness_failure_total, 'open_contracts': sum((v.get('station_sid') is not None for v in self.veh.values()))})
        return (info, rewards, costs, done)
