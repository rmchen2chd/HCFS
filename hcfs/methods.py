"""Method definitions shared by training and dispatch."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Method:
    dual: bool = False
    rcsc: bool = False
    certified_charging: bool = False
    energy_cost: bool = False
    fixed_penalty: bool = False
    safety_filter: str | None = None
    training_rematch: bool = False
    evaluation_rematch: bool = False

METHODS = {
    "mappo": Method(),
    "lagrangian_mappo": Method(dual=True),
    "energy_mappo": Method(dual=True, energy_cost=True),
    "penalty_mappo": Method(fixed_penalty=True),
    "hcfs": Method(dual=True, rcsc=True, certified_charging=True, evaluation_rematch=True),
    "mappo_rcsc": Method(rcsc=True, evaluation_rematch=True),
    "without_lagrangian": Method(rcsc=True, certified_charging=True, evaluation_rematch=True),
    "without_rcsc": Method(dual=True, certified_charging=True, evaluation_rematch=True),
    "without_deb": Method(dual=True, rcsc=True, evaluation_rematch=True),
    "ccf_basic": Method(safety_filter="chance", evaluation_rematch=True),
    "robust_optimization": Method(safety_filter="robust", evaluation_rematch=True),
}

def configure_environment(env, method):
    """The without-DEB variant also disables admission and certificate maintenance."""
    env.require_rcsc_screening = method.rcsc
    env.adaptive_deb_enabled = method.certified_charging
    env.station_admission_enabled = method.certified_charging
    env.use_full_horizon_admission = method.certified_charging
    env.certificate_maintenance_enabled = method.certified_charging
    env.soc_threshold_flag = not method.rcsc
    env.soc_threshold = 0.2
