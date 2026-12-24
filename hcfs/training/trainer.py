"""Forty-day training with two rollout updates and ten-step reward records."""
import json
from pathlib import Path
import numpy as np
import torch
from hcfs.learning.rollout import RolloutBuffer
from hcfs.learning.energy_mappo import EnergyRolloutBuffer, update_rollout, _energy_state
from hcfs.training.sampling import collect
from hcfs.training.updates import update, OPERATING_BUDGETS
from hcfs.training.checkpoints import save_checkpoint

class Trainer:
    """Train an initialized agent in a configured environment.

    The caller supplies external network/demand inputs and any paired initial weights.
    A safety-filter method must provide its installed session as collector; this class
    never substitutes unfiltered MAPPO for a missing CCF/robust filter.
    """
    def __init__(self, env, model, method, output, seed, collector=None):
        self.env, self.model, self.method = env, model, method
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.rng = np.random.RandomState(seed)
        self.collector = collector or (lambda mode: collect(env, model, method, mode=mode,
                                                          rematch=method.training_rematch))

    def record(self, name, row):
        with (self.output / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def train(self, episodes=40):
        n = len(self.env.get_agents())
        step_count = 0
        for episode in range(1, episodes + 1):
            self.env.reset()
            total_reward = block_reward = 0.
            for start, stop in ((0, 512), (512, 720)):
                if self.method.energy_cost:
                    buffer = EnergyRolloutBuffer(n, 39, 9, 10, learn_energy=True)
                else:
                    buffer = RolloutBuffer(n, 39, 9, 10, 3, gamma=.9, gae_lambda=.95)
                for step in range(start, stop):
                    actions, values = self.collector("sample")
                    energy_values = [self.model.energy_value(o, g) for o, g in zip(values["o_t"], values["g_t"])] if self.method.energy_cost else None
                    info, rewards, costs, done = self.env.step(actions, self.method.certified_charging)
                    if done != (step == 719):
                        raise RuntimeError("Unexpected episode boundary")
                    step_count += 1
                    reward = sum(rewards.values()) / n
                    block_reward += reward
                    total_reward += reward
                    item = {**values, "c_true_t": costs,
                            "r_t": np.asarray([rewards.get(v, 0.) for v in self.env.get_agents()], np.float32) * np.float32(.1),
                            "done_t": np.full(n, done, np.float32)}
                    if self.method.energy_cost:
                        buffer.add_step(energy_cost=info["JC4"], energy_values=energy_values, **item)
                    else:
                        buffer.add_step(**item)
                    if (step + 1) % 10 == 0:
                        self.record("rewards.jsonl", {"step": step_count, "episode": episode, "count": 10,
                                                     "reward_sum": block_reward, "mean_step_reward": block_reward / 10})
                        block_reward = 0.
                    if (step + 1) % 120 == 0:
                        print(f"Episode {episode}/{episodes}: {step + 1}/720", flush=True)
                if stop == 720:
                    vr, vc, ve = np.zeros(n, np.float32), np.zeros((n, 3), np.float32), np.zeros(n, np.float32)
                else:
                    _, following = self.collector("value")
                    vr, vc = following["vr_t"], following["vc_t"]
                    ve = np.asarray([self.model.energy_value(o, g) for o, g in zip(following["o_t"], following["g_t"])], np.float32) if self.method.energy_cost else None
                if self.method.energy_cost:
                    batch = buffer._batch(vr, vc, ve)
                    result = update_rollout(self.model, buffer, batch, rng=self.rng)
                else:
                    batch = buffer.compute_gae_and_flatten(vr, vc, np.asarray(OPERATING_BUDGETS, np.float32))
                    result = update(self.model, batch, self.method, self.rng, n)
                self.record("updates.jsonl", {"episode": episode, "step": step_count, **result})
            self.record("episodes.jsonl", {"episode": episode, "step": step_count, "mean_step_reward": total_reward / 720})
            save_checkpoint(self.model, step_count, str(self.output / f"episode_{episode:02}.pth"),
                            "Lagrangian" if self.method.dual else "others",
                            extra={"energy": _energy_state(self.model)} if self.method.energy_cost else None)
