"""Gradient clipping with an optional training observer."""
import torch

def clip_gradients(a, role, parameters, maximum):
    params = list(parameters)
    audit = getattr(a, '_daymean_audit', None)
    if audit is not None:
        for p in params:
            if p.grad is not None:
                audit.finite(p.grad, 'raw_gradient_' + role)
    value = torch.nn.utils.clip_grad_norm_(params, max_norm=maximum)
    if audit is not None:
        audit.finite(value, 'gradient_norm_' + role)
        norms = [torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None]
        post = float(torch.linalg.vector_norm(torch.stack(norms)).item()) if norms else 0.0
        audit.finite(post, 'post_clip_gradient_norm_' + role)
        audit.grad[role] = {'pre': float(value.item()), 'post': post}
    return value
