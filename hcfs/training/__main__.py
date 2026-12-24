"""Start HCFS training from packaged, frozen inputs and initial weights."""
import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import numpy as np
import torch
from hcfs.environment.simulator import GridConfig, FleetConfig, StationConfig, DemandConfig, TimeConfig, ActionSlots, CostThresholds
from hcfs.environment.route_energy import RouteEnergyEnvironment
from hcfs.environment.screened import ScreenedEnvironment
from hcfs.environment.resource_settings import SCENE_OPTIONS
from hcfs.learning.networks import MAPPOConfig
from hcfs.methods import METHODS, configure_environment
from hcfs.training.parameters import initial_model_sha256
from hcfs.training.trainer import Trainer

class TrainingEnvironment(RouteEnergyEnvironment, ScreenedEnvironment):
    pass

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()

def seed_stream(seed, label):
    # Preserve the recorded stream identifier, independently of package/module names.
    return int.from_bytes(hashlib.sha256(f"E19-B2/{seed}/{label}".encode()).digest()[:4], "big")

def prepare(root, scene, seed, work, episodes):
    settings = SCENE_OPTIONS[scene]
    days = []
    for index in range(1, episodes + 1):
        path = root / "data/inputs" / scene / f"training_{seed}_{index:02}.json"
        side = json.loads(path.with_suffix(".binding.json").read_bytes())
        if sha(path) != side["sha256"]:
            raise ValueError(f"Input hash mismatch: {path}")
        day = json.loads(path.read_bytes())
        if day["phase"] != "training" or day["seed"] != seed or day["day"] != index:
            raise ValueError(f"Input identity mismatch: {path}")
        days.append(day)
    weight = root / "weights" / scene / "hcfs" / str(seed) / "episode_00.pth"
    payload = torch.load(weight, map_location="cpu", weights_only=False)
    if payload["step"] != 0:
        raise ValueError("Training must start from initialization, not the day-40 weights")
    allowed = {field.name for field in fields(MAPPOConfig)}
    config = MAPPOConfig(**{key: value for key, value in payload["cfg"].items() if key in allowed})
    import hcfs.learning.networks as networks
    import hcfs.learning.mappo as mappo
    networks.DEVICE = mappo.DEVICE = torch.device("cpu")
    model = mappo.LagrangianMAPPO(config, 9)
    model.actor.load_state_dict(payload["actor"], strict=True)
    model.vr.load_state_dict(payload["vr"], strict=True)
    if len(payload["vc"]) != 3:
        raise ValueError("HCFS initialization requires three operational cost critics")
    for target, state in zip(model.vc, payload["vc"], strict=True):
        target.load_state_dict(state, strict=True)
    if "actor_opt" in payload: model.actor_opt.load_state_dict(payload["actor_opt"])
    if "v_opt" in payload: model.v_opt.load_state_dict(payload["v_opt"])
    if "lam" in payload: model.lam.copy_(torch.as_tensor(payload["lam"], dtype=torch.float32))
    model._Jc_ema = payload.get("Jc_ema")
    assets = root / "data/networks" / scene
    calibration = json.loads((assets / settings["energy_calibration_json"]).read_bytes())
    station_keys = {field.name for field in fields(StationConfig)}
    station = {key:value for key,value in settings.items() if key in station_keys}
    station["eta_c"] = 0.9
    env = TrainingEnvironment(
        days=days, mode="resource_pressure", evidence=work / "pairing", initialize_registry=work / "initial_learning.json",
        grid=GridConfig(network_file=str(assets/settings["network_file"]), network_one_based=settings["network_one_based"], fft_unit=settings["fft_unit"], length_unit=settings["length_unit"]),
        fleet=FleetConfig(N=settings["N"], E_min_soc=.2, reserve_soc=0., soc0_range=(.5,.7),
                          kwh_per_km=calibration["rate_kwh_per_km"], true_kwh_per_km=.2,
                          energy_upper_multiplier=calibration["upper_multiplier"], energy_quantile_level=.95,
                          energy_noise_sigma=.01, energy_predictor_sigma=.01, energy_noise_clip=False),
        stations=StationConfig(**station),
        demand=DemandConfig(lam_base=settings["lam_base"],short_trip_mean_km=settings["short_trip_mean_km"],
                            order_min_dist_km=settings["order_min_dist_km"],order_max_dist_km=settings["order_max_dist_km"],
                            deadline_slack_min=(settings["deadline_slack_low"],settings["deadline_slack_high"]),
                            cancel_after_min=settings["cancel_after_min"],cancel_grace_min=0,pickup_wait_limit_sec=None),
        timecfg=TimeConfig(dt_upper_sec=120,dt_lower_sec=60,episode_minutes=1440,seed=seed),
        slots=ActionSlots(K_orders=5,R_reloc=2,F_stations=2),
        costs=CostThresholds(d1_deplete=.4,d2_sla=.5,d3_cap=.1,Lmax_sec=300.,pickup_window_sec=300.,press_occ_threshold=.9,press_power_threshold=.9))
    configure_environment(env, METHODS["hcfs"])
    env.rejected_waiting_enabled = True
    env._b8_skip_satisfied_arrival = True
    env.use_projected_recovery_admission = True
    env.rcsc_post_task_reserve_soc = env.rcsc_direct_charge_reserve_soc = 0.
    env._e12_initial_learning_hash = initial_model_sha256(model)
    return env, model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENE_OPTIONS, default="siouxfalls")
    parser.add_argument("--seed", type=int, choices=(41002,41003,41004), default=41002)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="Load inputs, weights and environment only; zero simulation steps")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 40:parser.error("episodes must be within 1..40")
    root = Path(__file__).resolve().parents[2]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(seed_stream(args.seed,"policy"))
    if args.check:
        with TemporaryDirectory(prefix="hcfs_startup_") as folder:
            env, model = prepare(root,args.scene,args.seed,Path(folder),args.episodes)
            from hcfs.training.sampling import collect
            _, values = collect(env,model,METHODS["hcfs"],mode="value",rematch=False)
            if values["o_t"].shape != (SCENE_OPTIONS[args.scene]["N"],39):
                raise ValueError("Unexpected observation shape")
            print(json.dumps({"status":"STARTUP_PASS","scene":args.scene,"seed":args.seed,"episodes":args.episodes,"environment_steps":0,"optimizer_updates":0}))
        return
    if args.output is None:parser.error("--output is required for training")
    output = args.output.expanduser().resolve()
    if output == root or root / "data" in output.parents or root / "weights" in output.parents or root / "training_records" in output.parents:
        parser.error("Output must be a new run directory outside packaged inputs, weights and records")
    output.mkdir(parents=True,exist_ok=False)
    env,model = prepare(root,args.scene,args.seed,output,args.episodes)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(seed_stream(args.seed,"policy"))
    trainer=Trainer(env,model,METHODS["hcfs"],output/"training",args.seed)
    trainer.rng=np.random.RandomState(seed_stream(args.seed,"ppo"))
    trainer.train(args.episodes)

if __name__ == "__main__":main()
