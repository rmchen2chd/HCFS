"""Time-major rollout storage and generalized advantage estimation."""
from typing import Dict
import numpy as np
EPS = 1e-09

class RolloutBuffer:

    def __init__(self, N: int, obs_dim: int, g_dim: int, act_dim: int, K: int, gamma: float, gae_lambda: float):
        self.N = N
        self.obs_dim = obs_dim
        self.g_dim = g_dim
        self.act_dim = act_dim
        self.K = K
        if gamma != 0.9 or gae_lambda != 0.95:
            raise ValueError('Training requires gamma=0.9 and GAE lambda=0.95')
        self.gamma = gamma
        self.lam = gae_lambda
        self.clear()

    def clear(self):
        self.o = []
        self.g = []
        self.a = []
        self.logp = []
        self.mask = []
        self.learn = []
        self.r = []
        self.c_true = []
        self.done = []
        self.vr = []
        self.vc = []

    def __len__(self):
        return len(self.o)

    def add_step(self, o_t: np.ndarray, g_t: np.ndarray, a_t: np.ndarray, logp_t: np.ndarray, mask_t: np.ndarray, learn_t: np.ndarray, r_t: np.ndarray, c_true_t: np.ndarray, done_t: np.ndarray, vr_t: np.ndarray, vc_t: np.ndarray):
        self.o.append(o_t.astype(np.float32))
        self.g.append(g_t.astype(np.float32))
        self.a.append(a_t.astype(np.int64))
        self.logp.append(logp_t.astype(np.float32))
        self.mask.append(mask_t.astype(np.float32))
        self.learn.append(learn_t.astype(np.float32))
        self.r.append(r_t.astype(np.float32))
        self.c_true.append(c_true_t.astype(np.float32))
        self.done.append(done_t.astype(np.float32))
        self.vr.append(vr_t.astype(np.float32))
        self.vc.append(vc_t.astype(np.float32))

    def compute_gae_and_flatten(self, last_vr: np.ndarray, last_vc: np.ndarray, d_th: np.ndarray) -> Dict[str, np.ndarray]:
        T = len(self)
        (N, K) = (self.N, self.K)
        o = np.asarray(self.o)
        g = np.asarray(self.g)
        a = np.asarray(self.a)
        logp = np.asarray(self.logp)
        mask = np.asarray(self.mask)
        learn = np.asarray(self.learn)
        r = np.asarray(self.r)
        c_true_global = np.asarray(self.c_true)
        B = T * N
        c_true_step = np.repeat(c_true_global, N, axis=0)
        done = np.asarray(self.done)
        vr = np.asarray(self.vr)
        vc = np.asarray(self.vc)
        vr_next = np.concatenate([vr[1:], last_vr[None, :]], axis=0)
        vc_next = np.concatenate([vc[1:], last_vc[None, :, :]], axis=0)
        adv_r = np.zeros((T, N), dtype=np.float32)
        adv_c = np.zeros((T, N, K), dtype=np.float32)
        ret_r = np.zeros((T, N), dtype=np.float32)
        ret_c = np.zeros((T, N, K), dtype=np.float32)
        gae_r = np.zeros((N,), dtype=np.float32)
        gae_c = np.zeros((N, K), dtype=np.float32)
        for t in reversed(range(T)):
            nonterminal = 1.0 - done[t]
            delta_r = r[t] + self.gamma * nonterminal * vr_next[t] - vr[t]
            gae_r = delta_r + self.gamma * self.lam * nonterminal * gae_r
            adv_r[t] = gae_r
            ret_r[t] = adv_r[t] + vr[t]
            c_true = np.expand_dims(c_true_global[t], axis=0)
            c_true = np.repeat(c_true, N, axis=0)
            delta_c = c_true + self.gamma * nonterminal[:, None] * vc_next[t] - vc[t]
            gae_c = delta_c + self.gamma * self.lam * nonterminal[:, None] * gae_c
            adv_c[t] = gae_c
            ret_c[t] = adv_c[t] + vc[t]
        return {'o': o.reshape(B, -1), 'g': g.reshape(B, -1), 'a': a.reshape(B), 'logp': logp.reshape(B), 'mask': mask.reshape(B, mask.shape[-1]), 'learn': learn.reshape(B), 'adv_r': adv_r.reshape(B), 'adv_c': adv_c.reshape(B, K), 'ret_r': ret_r.reshape(B), 'ret_c': ret_c.reshape(B, K), 'c_true_step': c_true_step.reshape(B, K), 'd': d_th.astype(np.float32)}
