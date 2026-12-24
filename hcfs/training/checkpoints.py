"""Model checkpoint serialization and training-state recovery."""
import os
import random
from typing import Dict, Any, Optional
import numpy as np
import torch
from hcfs.learning.mappo import LagrangianMAPPO

def save_checkpoint(algo, step: int, ckpt_path: str, algo_type: str, extra: Optional[Dict[str, Any]]=None, experiment_manifest: Optional[Dict[str, Any]]=None, training_state: Optional[Dict[str, Any]]=None):
    """Robust checkpoint (algo has no state_dict() in your current codebase)."""
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    payload: Dict[str, Any] = {'step': int(step)}
    if extra:
        payload.update(extra)
    if experiment_manifest is not None:
        payload['experiment_manifest'] = experiment_manifest
    payload['actor'] = algo.actor.state_dict()
    payload['vr'] = algo.vr.state_dict()
    payload['vc'] = [m.state_dict() for m in algo.vc]
    if algo_type == 'Lagrangian':
        payload['lam'] = algo.lam.detach().cpu().numpy()
        payload['Jc_ema'] = None if algo._Jc_ema is None else algo._Jc_ema.copy()
    if training_state is not None:
        payload['training_state_version'] = 1
        payload['training_state'] = training_state
    if hasattr(algo, 'actor_opt'):
        payload['actor_opt'] = algo.actor_opt.state_dict()
    if hasattr(algo, 'v_opt'):
        payload['v_opt'] = algo.v_opt.state_dict()
    if hasattr(algo, 'cfg'):
        try:
            payload['cfg'] = vars(algo.cfg)
        except Exception:
            payload['cfg'] = str(algo.cfg)
    torch.save(payload, ckpt_path)

def capture_training_state(kpi, best_score: float, ppo_phases: int, dual_updates: int, optimizer_steps: int=0) -> Dict[str, Any]:
    return {'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(), 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, 'kpi_buffers': {key: list(values) for (key, values) in kpi.buf.items()}, 'best_score': float(best_score), 'ppo_phases': int(ppo_phases), 'dual_updates': int(dual_updates), 'optimizer_steps': int(optimizer_steps)}

def load_training_checkpoint(algo, path: str, expected_manifest: Dict[str, Any], episode_steps: int) -> Dict[str, Any]:
    """Resume only a complete episode from the same code and effective configuration."""
    try:
        payload = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location='cpu')
    state = payload.get('training_state')
    if payload.get('training_state_version') != 1 or not isinstance(state, dict):
        raise ValueError('Checkpoint lacks complete C1 training state; legacy checkpoints cannot resume')
    step = int(payload.get('step', -1))
    if step < 0 or step % episode_steps != 0:
        raise ValueError('Training can resume only from a complete episode boundary')
    saved_manifest = payload.get('experiment_manifest', {})
    for key in ('effective_config_sha256', 'source_sha256'):
        if saved_manifest.get(key) != expected_manifest.get(key):
            raise ValueError(f'Resume checkpoint {key} differs from current run')
    if saved_manifest.get('model_config') != expected_manifest.get('model_config'):
        raise ValueError('Resume checkpoint MAPPO configuration differs from current run')
    saved_settings = saved_manifest.get('training_settings', {})
    current_settings = expected_manifest.get('training_settings', {})
    for key in ('rollout_steps', 'ppo_epochs', 'batch_size', 'dual_beta', 'dual_lam_max'):
        if saved_settings.get(key) != current_settings.get(key):
            raise ValueError(f'Resume checkpoint training setting {key} differs')
    if isinstance(algo, LagrangianMAPPO) and ('lam' not in payload or 'Jc_ema' not in payload):
        raise ValueError('Resume checkpoint lacks dual multiplier or EMA')
    if isinstance(algo, LagrangianMAPPO) and payload['Jc_ema'] is None:
        raise ValueError('Complete-episode checkpoint has an uninitialized dual EMA')
    for (key, model) in (('actor', algo.actor), ('vr', algo.vr)):
        model.load_state_dict(payload[key])
    for (model, weights) in zip(algo.vc, payload['vc']):
        model.load_state_dict(weights)
    algo.actor_opt.load_state_dict(payload['actor_opt'])
    algo.v_opt.load_state_dict(payload['v_opt'])
    if isinstance(algo, LagrangianMAPPO):
        algo.lam.copy_(torch.as_tensor(payload['lam'], dtype=algo.lam.dtype, device=algo.lam.device))
        ema = payload['Jc_ema']
        algo._Jc_ema = None if ema is None else np.asarray(ema, dtype=np.float32).copy()
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])
    torch.set_rng_state(state['torch_rng'])
    if torch.cuda.is_available() and state.get('cuda_rng') is not None:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return {'step': step, **state}
