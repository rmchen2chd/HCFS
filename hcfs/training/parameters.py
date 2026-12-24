"""Model parameter identity."""
import hashlib

def initial_model_sha256(algo) -> str:
    digest = hashlib.sha256()
    for (name, module) in (('actor', algo.actor), ('reward_critic', algo.vr), *((f'cost_critic_{idx}', critic) for (idx, critic) in enumerate(algo.vc))):
        for (key, tensor) in module.state_dict().items():
            value = tensor.detach().cpu().contiguous()
            digest.update(f'{name}/{key}/{value.dtype}/{tuple(value.shape)}'.encode('utf-8'))
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()
