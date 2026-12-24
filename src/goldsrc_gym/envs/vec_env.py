"""
Rank 4 — Vectorized `GoldSrcVectorEnv` batch runner (Gymnasium / PufferLib compatible).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import numpy as np

from goldsrc_gym.envs.single_env import GoldSrcGymEnv
from goldsrc_gym.procedural_gyms.specs import FaultInjectionConfig
from goldsrc_gym.types import ActionCmd, Observation


class GoldSrcVectorEnv:
    """Synchronous batched multi-worker environment with automatic episode reset."""

    def __init__(
        self,
        num_envs: int = 8,
        gym_id: str = "crouch_jump",
        *,
        seed: int = 1337,
        render_rgb: bool = False,
        faults: FaultInjectionConfig | None = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = int(num_envs)
        self.gym_id = gym_id
        self.envs: list[GoldSrcGymEnv] = [
            GoldSrcGymEnv(
                gym_id=gym_id,
                seed=seed + i * 9973,
                render_rgb=render_rgb,
                faults=faults,
            )
            for i in range(self.num_envs)
        ]

    def reset(self, *, seed: int | None = None) -> list[Observation]:
        obs_batch: list[Observation] = []
        for idx, env in enumerate(self.envs):
            sub_seed = (seed + idx * 9973) if seed is not None else None
            obs, _ = env.reset(seed=sub_seed)
            obs_batch.append(obs)
        return obs_batch

    def sample_random_actions(self) -> list[ActionCmd]:
        return [env.sample_random_action() for env in self.envs]

    def step(
        self, actions: Sequence[ActionCmd]
    ) -> tuple[list[Observation], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}")

        next_obs: list[Observation] = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []

        for idx, (env, act) in enumerate(zip(self.envs, actions)):
            obs, rew, done, info = env.step(act)
            if done:
                info["terminal_observation"] = obs
                obs, _ = env.reset()
            next_obs.append(obs)
            rewards[idx] = rew
            dones[idx] = done
            infos.append(info)

        return next_obs, rewards, dones, infos

    def close(self) -> None:
        for env in self.envs:
            env.close()
