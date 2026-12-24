"""Energy-rate fitting and calibrated route-energy budgets."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List
SPLITS = ('fit', 'calibration', 'test')

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda : handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def read_energy_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    groups: Dict[str, set] = {split: set() for split in SPLITS}
    with path.open('r', newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        required = {'distance_km', 'energy_kwh', 'split'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Energy CSV requires columns: {', '.join(sorted(required))}")
        for (line, row) in enumerate(reader, start=2):
            split = str(row['split']).strip().lower()
            if split not in SPLITS:
                raise ValueError(f'Row {line}: split must be fit, calibration, or test')
            try:
                distance = float(row['distance_km'])
                energy = float(row['energy_kwh'])
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Row {line}: invalid distance or energy') from exc
            if not math.isfinite(distance) or not math.isfinite(energy) or distance <= 0 or (energy < 0):
                raise ValueError(f'Row {line}: require finite distance_km > 0 and energy_kwh >= 0')
            trip_id = str(row.get('trip_id', '')).strip()
            if trip_id:
                groups[split].add(trip_id)
            rows.append({'split': split, 'distance_km': distance, 'energy_kwh': energy})
    if any((groups[a] & groups[b] for a in SPLITS for b in SPLITS if a < b)):
        raise ValueError('trip_id must not occur in more than one data split')
    return rows

def fit_energy_calibration(rows: List[Dict[str, Any]], quantile: float=0.95) -> Dict[str, Any]:
    if not 0 < quantile < 1:
        raise ValueError('quantile must lie strictly between 0 and 1')
    parts = {split: [row for row in rows if row['split'] == split] for split in SPLITS}
    if any((not parts[split] for split in SPLITS)):
        raise ValueError('fit, calibration, and test splits must all be nonempty')
    rate = sum((row['energy_kwh'] for row in parts['fit'])) / sum((row['distance_km'] for row in parts['fit']))
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError('fitted energy rate must be positive and finite')
    ratios = sorted((row['energy_kwh'] / (rate * row['distance_km']) for row in parts['calibration']))
    rank = math.ceil((len(ratios) + 1) * quantile)
    if rank > len(ratios):
        raise ValueError('calibration split is too small for this finite-sample quantile')
    upper_multiplier = max(1.0, ratios[rank - 1])
    if upper_multiplier <= 0:
        raise ValueError('calibrated upper multiplier must be positive')

    def audit(part: List[Dict[str, Any]]) -> Dict[str, Any]:
        exceedances = [max(0.0, row['energy_kwh'] - rate * row['distance_km'] * upper_multiplier) for row in part]
        failures = sum((value > 1e-09 for value in exceedances))
        return {'count': len(part), 'exceedance_count': failures, 'empirical_coverage': 1.0 - failures / len(part), 'total_excess_kwh': sum(exceedances)}
    return {'schema_version': 1, 'method': 'split_conformal_one_sided_ratio', 'quantile': quantile, 'rate_kwh_per_km': rate, 'upper_multiplier': upper_multiplier, 'calibration_rank': rank, 'fit_count': len(parts['fit']), 'calibration': audit(parts['calibration']), 'test': audit(parts['test'])}

def load_energy_calibration(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema_version') != 1 or payload.get('method') != 'split_conformal_one_sided_ratio':
        raise ValueError(f'Unsupported energy calibration artifact: {path}')
    for key in ('rate_kwh_per_km', 'upper_multiplier', 'quantile'):
        if key not in payload or not math.isfinite(float(payload[key])) or float(payload[key]) <= 0:
            raise ValueError(f'Invalid energy calibration value: {key}')
    if float(payload['quantile']) >= 1:
        raise ValueError('Invalid energy calibration quantile')
    if float(payload['upper_multiplier']) < 1:
        raise ValueError('Energy upper multiplier must be at least one')
    source_hash = payload.get('source_csv_sha256', '')
    if not isinstance(source_hash, str) or len(source_hash) != 64 or any((char not in '0123456789abcdef' for char in source_hash.lower())):
        raise ValueError('Energy calibration artifact lacks a valid source CSV hash')
    if int(payload.get('fit_count', 0)) <= 0:
        raise ValueError('Energy calibration artifact lacks fit records')
    for split in ('calibration', 'test'):
        audit = payload.get(split, {})
        if int(audit.get('count', 0)) <= 0 or not 0 <= float(audit.get('empirical_coverage', -1)) <= 1:
            raise ValueError(f'Energy calibration artifact lacks valid {split} audit')
    return payload
