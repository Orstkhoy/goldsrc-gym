"""
Rank 6 — Vectorized Recurrent Rollout Buffer with Generalized Advantage Estimation (`GAE`).
"""

from __future__ import annotations

import numpy as np


class RecurrentRolloutBuffer:
    """Fixed-horizon `(T, N)` trajectory buffer with episode-boundary GAE(lambda)."""

    def __init__(
        self,
        horizon: int,
        num_envs: int,
        obs_dim: int,
        hidden_dim: int,
        act_dim: int,
    ) -> None:
        self.horizon = int(horizon)
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.act_dim = int(act_dim)

        self.obs = np.zeros((self.horizon, self.num_envs, self.obs_dim), dtype=np.float32)
        self.hidden = np.zeros((self.horizon, self.num_envs, self.hidden_dim), dtype=np.float32)
        self.actions = np.zeros((self.horizon, self.num_envs, self.act_dim), dtype=np.int64)
        self.log_probs = np.zeros((self.horizon, self.num_envs), dtype=np.float32)
        self.rewards = np.zeros((self.horizon, self.num_envs), dtype=np.float32)
        self.dones = np.zeros((self.horizon, self.num_envs), dtype=np.float32)
        self.values = np.zeros((self.horizon, self.num_envs), dtype=np.float32)
        self.advantages = np.zeros((self.horizon, self.num_envs), dtype=np.float32)
        self.returns = np.zeros((self.horizon, self.num_envs), dtype=np.float32)
        # False for steps that no real worker produced (disabled engine workers). Never trained on.
        self.valid = np.ones((self.horizon, self.num_envs), dtype=bool)
        self.ptr = 0

    def clear(self) -> None:
        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        hidden: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        valid: np.ndarray | None = None,
    ) -> None:
        if self.ptr >= self.horizon:
            raise IndexError("RecurrentRolloutBuffer is full; call clear() before adding more steps")
        t = self.ptr
        self.obs[t] = obs
        self.hidden[t] = hidden
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.rewards[t] = rewards
        self.dones[t] = dones.astype(np.float32)
        self.values[t] = values
        self.valid[t] = True if valid is None else valid
        self.ptr += 1

    def compute_gae(
        self,
        last_values: np.ndarray,
        *,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
    ) -> None:
        gae = np.zeros(self.num_envs, dtype=np.float32)
        for t in reversed(range(self.ptr)):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = last_values if t == self.ptr - 1 else self.values[t + 1]
            delta = self.rewards[t] + float(gamma) * next_val * next_non_terminal - self.values[t]
            gae = delta + float(gamma) * float(gae_lambda) * next_non_terminal * gae
            self.advantages[t] = gae
        self.returns[: self.ptr] = self.advantages[: self.ptr] + self.values[: self.ptr]
