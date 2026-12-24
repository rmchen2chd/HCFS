"""Demand and energy input identity and deterministic pairing."""
import hashlib
import json
import re
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import numpy as np
VERSION = 'E12/day-initial-and-energy-table/v1'
PAIRED_FIELDS = ('network_hash', 'calibration_hash', 'configuration_hash', 'initial_vehicle_state_hash', 'initial_station_state_hash', 'initial_order_state_hash', 'demand_tape_hash', 'energy_input_hash')
HASH = re.compile('[0-9a-f]{64}')

def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'), ensure_ascii=False).encode()

def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def seed_for(domain, phase, seed, day):
    if domain not in {'initial', 'energy'} or phase not in {'training', 'evaluation'}:
        raise ValueError('unregistered RNG domain')
    return int(digest([VERSION, domain, phase, seed, day])[:8], 16)

@contextmanager
def isolated_initial_rng(phase, seed, day):
    original = np.random.get_state()
    try:
        np.random.seed(seed_for('initial', phase, seed, day))
        yield
    finally:
        np.random.set_state(original)

class DayTape:
    """Full exogenous energy grid plus the actually emitted, ordered demand."""

    def __init__(self, energy_values):
        data = np.array(energy_values, dtype='<f8', copy=True, order='C')
        if data.ndim != 2 or not data.size or (not np.isfinite(data).all()):
            raise ValueError('invalid energy tape')
        data.setflags(write=False)
        self._energy = data
        self.energy_hash = hashlib.sha256(canonical(list(data.shape)) + data.tobytes()).hexdigest()
        self._demand = hashlib.sha256(b'E12/demand-chain/v1').digest()
        self._count = 0

    @classmethod
    def draw_for_live_run(cls, phase, seed, day, horizon, fleet_size, sigma):
        rng = np.random.default_rng(seed_for('energy', phase, seed, day))
        return cls(rng.normal(0.0, sigma, (horizon, fleet_size)))

    def noise(self, step, vid):
        if not 0 <= step < self._energy.shape[0] or not 0 <= vid < self._energy.shape[1]:
            raise ValueError('energy tape index out of bounds')
        return float(self._energy[step, vid])

    def record_demand(self, index, t_sec, orders):
        if index != self._count:
            raise ValueError('missing or duplicate demand call')
        self._demand = hashlib.sha256(self._demand + canonical([index, t_sec, orders])).digest()
        self._count += 1

    def complete(self, expected_calls):
        if self._count != expected_calls:
            raise ValueError('incomplete demand tape')
        return {'demand_tape_hash': self._demand.hex(), 'energy_input_hash': self.energy_hash}

def initial_hashes(vehicles, stations, pending, active):
    return {'initial_vehicle_state_hash': digest(vehicles), 'initial_station_state_hash': digest(stations), 'initial_order_state_hash': digest({'pending': pending, 'active': active})}

def pair_id(phase, train_seed, eval_seed, day):
    if phase not in {'training', 'evaluation'} or type(train_seed) is not int or type(day) is not int or (day < 1):
        raise ValueError('invalid pair coordinates')
    if phase == 'training' and eval_seed is not None or (phase == 'evaluation' and type(eval_seed) is not int):
        raise ValueError('unexpected evaluation seed')
    return f"{phase}:{train_seed}:{(eval_seed if eval_seed is not None else '-')}:{day}"

def verify_pairs(records, expected_ids, arm_config_hashes, expected_shared, evidence_kind='live'):
    if evidence_kind not in {'live', 'fixture'}:
        raise ValueError('unknown evidence kind')
    expected = set(expected_ids)
    if not expected or set(arm_config_hashes) != {'P', 'W'}:
        raise ValueError('expected pair IDs and both arm hashes are required')
    if set(expected_shared) != set(PAIRED_FIELDS[:3]):
        raise ValueError('expected network, P1 and shared configuration hashes are required')
    pairs = defaultdict(dict)
    for record in records:
        key = pair_id(record['phase'], record['training_seed'], record['evaluation_seed'], record['day_index'])
        group = record['policy_group']
        if record['evidence_kind'] != evidence_kind or record['pair_id'] != key or key not in expected or (group not in {'P', 'W'}):
            raise ValueError('wrong pair, arm, or evidence kind')
        if group in pairs[key]:
            raise ValueError(f'duplicate {key} {group}')
        if record['arm_configuration_hash'] != arm_config_hashes[group]:
            raise ValueError(f'unbound arm configuration: {key} {group}')
        if any((record.get(k) != v for (k, v) in expected_shared.items())):
            raise ValueError(f'unexpected shared bindings: {key}')
        fields = PAIRED_FIELDS + (('initial_learning_state_hash',) if record['phase'] == 'training' else ())
        for field in fields:
            if not isinstance(record.get(field), str) or not HASH.fullmatch(record[field]):
                raise ValueError(f'invalid or missing {field}: {key}')
        pairs[key][group] = record
    if set(pairs) != expected or any((set(v) != {'P', 'W'} for v in pairs.values())):
        raise ValueError('missing or unpaired record')
    for (key, pair) in pairs.items():
        fields = PAIRED_FIELDS + (('initial_learning_state_hash',) if pair['P']['phase'] == 'training' else ())
        if any((pair['P'][f] != pair['W'][f] for f in fields)):
            mismatch = [f for f in fields if pair['P'][f] != pair['W'][f]]
            raise ValueError(f'pair {key} differs in {mismatch}')
    return len(pairs)

def write_new_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
