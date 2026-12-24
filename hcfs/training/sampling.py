"""Policy-slot sampling, rollout records and post-sampling coordination."""
import numpy as np
from hcfs.training.observations import assert_sampled_slot, build_obs_aug, feasible_mask_slots
from hcfs.safety.rematching import resolve_conflicts

def collect(env, model, method, *, mode="sample", rematch=False):
    """Keep the sampled index/log-probability even if execution is coordinated later."""
    if method.safety_filter:
        raise ValueError("Use the installed safety-filter session as the collector for this method")
    shield = env.build_shield() if method.rcsc else None
    actions, rows, trace = {}, [], []
    for vehicle_id in env.get_agents():
        obs, vehicle, context = env.get_obs(vehicle_id)
        choices = env.get_candidate_actions(vehicle_id, shield, method.rcsc,
                                            admission_flag=method.certified_charging)
        mask = feasible_mask_slots(env, choices)
        obs = build_obs_aug(env, obs, vehicle, mask)
        learn = mode != "value" and not vehicle["locked"]
        if learn:
            slot, packet = model.act(obs, context, mask_slots=mask, greedy=mode == "greedy")
            action = choices[slot]
            assert_sampled_slot(env, action, slot)
            trace.append({"vehicle_id": vehicle_id, "candidates": choices})
        else:
            reward_value, cost_value = model.value(obs, context)
            packet = {"logp": 0., "v_r": reward_value, "v_c": cost_value}
            slot, action = 9, {"type": "noop", "target": None, "rank": 0}
        actions[vehicle_id] = action
        rows.append((obs, context, slot, packet["logp"], mask, float(learn), packet["v_r"], packet["v_c"]))
    columns = ("o_t", "g_t", "a_t", "logp_t", "mask_t", "learn_t", "vr_t", "vc_t")
    values = {key: np.asarray(column, np.float32) for key, column in zip(columns, zip(*rows, strict=True), strict=True)}
    if not all(np.isfinite(value).all() for value in values.values()):
        raise FloatingPointError("Nonfinite policy output")
    if rematch and mode != "value":
        eligible_trace = trace
        if not method.rcsc:
            eligible_trace = []
            for row in trace:
                vehicle = env.veh[row["vehicle_id"]]
                candidates = [{**action, "_shield_status": "accepted"}
                              for action in row["candidates"]
                              if action["type"] == "order" and vehicle["E"] >= vehicle["E_min"] - 1e-7]
                eligible_trace.append({"vehicle_id": row["vehicle_id"], "candidates": candidates})
        _, changes = resolve_conflicts(env.get_agents(), env.pending, env.t_sec, actions, eligible_trace)
        if not method.rcsc:
            for action in changes.values():
                action.pop("_shield_status", None)
        actions.update(changes)
    return actions, values
