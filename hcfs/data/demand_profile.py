"""Build hourly continuation statistics from training demand only."""
import json, time
from collections import Counter
from hcfs.baselines.continuation import aligned

def build(args, env, write, sha):
    started = time.perf_counter()
    path = args.output_root / 'model/Continuation_Profile.json'
    if path.exists():
        raise ValueError('Existing profile preserved; no automatic refit')
    bins = [dict(n=0, road=0.0, fare=0.0, seconds=0.0, pickup=Counter()) for _ in range(24)]
    sources = {}
    for day in range(1, 21):
        source = args.input_root / 'inputs' / f'training_41002_{day:02}.json'
        side = json.loads(source.with_suffix('.binding.json').read_bytes())
        h = sha(source)
        if side['sha256'] != h or side['binding']['phase'] != 'training':
            raise ValueError('Training input identity mismatch')
        tape = json.loads(source.read_bytes())
        if tape['phase'] != 'training' or tape['seed'] != 41002 or tape['tlc_date'] != f'2024-10-{day:02}':
            raise ValueError('Training calendar mismatch')
        sources[str(source)] = h
        for batch in tape['demand']:
            t = float(batch['t_sec'])
            if t >= 86400:
                continue
            b = bins[int(t // 3600)]
            for order in batch['orders']:
                src = int(order['pickup_node'])
                dst = int(order['drop_node'])
                b['n'] += 1
                b['pickup'][src] += 1
                b['road'] += float(env._dist_nodes(src, dst))
                b['fare'] += float(env._order_trip_dist_km(order))
                b['seconds'] += aligned(float(env._time_nodes(src, dst)))
    hours = []
    for b in bins:
        n = b['n']
        hours.append(dict(requests_per_day=n / 20, mean_loaded_road_km=b['road'] / n if n else 0.0, mean_fare_km=b['fare'] / n if n else 0.0, mean_loaded_sec=b['seconds'] / n if n else 0.0, pickup_probability={str(k): v / n for (k, v) in sorted(b['pickup'].items())}))
    data = dict(schema='E30-training-fluid-inventory-v1', training_dates=20, seed=41002, hours=hours, sources=sources, assumptions='Equal fleet share; no future realized orders; stationary location until next request; homogeneous single-inventory service approximation; no further recharge in continuation', economics=dict(reward_per_km=float(env.dcfg.reward_per_km), cost_per_km=float(env.fcfg.cost_per_km), price_buy=float(env.scfg.price_buy), eta_c=float(env.scfg.eta_c)), model_parameters_tuned=False, preprocessing_sec=time.perf_counter() - started)
    write(path, data)
    return data
