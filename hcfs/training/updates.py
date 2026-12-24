"""Three PPO epochs followed by one rollout-level dual update."""
import numpy as np
from hcfs.learning.cost_statistics import rollout_cost

OPERATING_BUDGETS = (0.4, 0.5, 0.1)

def update(model, batch, method, rng, fleet_size):
    size = len(batch["o"])
    if size not in (512 * fleet_size, 208 * fleet_size):
        raise ValueError("A rollout must contain 512 or 208 coarse steps")
    indices = np.arange(size)
    calls = 0
    latest = {}
    for _ in range(3):
        rng.shuffle(indices)
        for start in range(0, size, 512):
            selected = indices[start:start + 512]
            minibatch = {key: value[selected] if isinstance(value, np.ndarray) and value.ndim and len(value) == size
                         else value for key, value in batch.items()}
            latest = model.update(minibatch)
            calls += 1
    costs = rollout_cost(batch["c_true_step"], fleet_size)
    result = {"optimizer_minibatches": calls, "normalized_discounted_costs": costs.tolist(),
              "last_minibatch": {key: np.asarray(value).tolist() for key, value in latest.items()}}
    if method.dual:
        result["lambda"] = np.asarray(model.update_dual(costs, np.asarray(OPERATING_BUDGETS, np.float32),
                                                        beta=0.5, lam_max=50.)).tolist()
    return result
