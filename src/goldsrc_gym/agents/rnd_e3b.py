"""
Rank 6 — Intrinsic Curiosity Suite: Random Network Distillation (`RND`)
+ Elliptical Episodic Bonus (`E3B` via $O(d^2)$ Sherman-Morrison inverse covariance).

Crucial Taint Invariant:
  Whenever `tainted[i] == True`, neither the global RND predictor nor worker `i`'s
  episodic E3B covariance matrix is updated, and both bonuses return `0.0`.
"""

from __future__ import annotations

import numpy as np
from goldsrc_gym.types import Observation, RAY_H, RAY_W


def extract_policy_feature_vector(obs: Observation) -> np.ndarray:
    """
    Build a compact 76-D fair sensory vector (`64` pooled 3D RayGrid cells + `12` proprioception)
    strictly excluding all hidden `OracleTelemetry` counters!
    """
    # Downsample 36x64 RayGrid depth into 4x16 = 64 spatial bins in [0, 1]
    grid = obs.ray_depth_q16.reshape(4, 9, 16, 4).mean(axis=(1, 3)).astype(np.float32) / 65535.0
    ray_64 = (1.0 - grid).reshape(64)

    proprio_12 = np.array(
        [
            obs.origin_g[0] / 1024.0,
            obs.origin_g[1] / 1024.0,
            obs.origin_g[2] / 512.0,
            obs.velocity_g[0] / 320.0,
            obs.velocity_g[1] / 320.0,
            obs.velocity_g[2] / 320.0,
            obs.view_angles_deg[0] / 360.0,
            obs.view_angles_deg[1] / 90.0,
            float(obs.health) / 100.0,
            float(obs.armor) / 100.0,
            float(obs.active_clip) / 30.0,
            float(obs.locomotion_flags & 0xFF) / 255.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([ray_64, proprio_12], axis=0)


class RndE3bCuriosity:
    """Combined global `RND` prediction-error novelty + per-worker `E3B` elliptical bonus."""

    def __init__(
        self,
        num_envs: int,
        *,
        obs_dim: int = 76,
        embed_dim: int = 32,
        e3b_ridge: float = 0.1,
        rnd_lr: float = 0.015,
        seed: int = 2026,
    ) -> None:
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.embed_dim = int(embed_dim)
        self.e3b_ridge = float(e3b_ridge)
        self.rnd_lr = float(rnd_lr)

        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(self.obs_dim)

        # Fixed RND random target network (2-layer ReLU)
        self.t_w1 = rng.normal(0.0, scale, size=(self.obs_dim, 64)).astype(np.float32)
        self.t_w2 = rng.normal(0.0, 1.0 / np.sqrt(64.0), size=(64, self.embed_dim)).astype(np.float32)

        # Online trainable RND predictor network
        self.p_w1 = rng.normal(0.0, scale, size=(self.obs_dim, 64)).astype(np.float32)
        self.p_b1 = np.zeros(64, dtype=np.float32)
        self.p_w2 = rng.normal(0.0, 1.0 / np.sqrt(64.0), size=(64, self.embed_dim)).astype(np.float32)
        self.p_b2 = np.zeros(self.embed_dim, dtype=np.float32)

        # Welford running variance for RND error normalization
        self._rnd_count = 1e-4
        self._rnd_mean = 0.0
        self._rnd_m2 = 1.0

        # Per-worker episodic inverse covariance C_i^{-1} = (1 / ridge) * I
        inv_eye = (1.0 / self.e3b_ridge) * np.eye(self.embed_dim, dtype=np.float32)
        self.cov_inv = np.repeat(inv_eye[None, :, :], self.num_envs, axis=0)

    def reset_worker(self, env_idx: int) -> None:
        self.cov_inv[env_idx] = (1.0 / self.e3b_ridge) * np.eye(self.embed_dim, dtype=np.float32)

    def _target_embed(self, x: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, x @ self.t_w1)
        z = h @ self.t_w2
        norm = float(np.linalg.norm(z))
        return (z / max(norm, 1e-6)).astype(np.float32)

    def step_worker(
        self,
        env_idx: int,
        feat_vec: np.ndarray,
        *,
        tainted: bool,
        update_predictor: bool = True,
    ) -> tuple[float, float]:
        """
        Return `(rnd_bonus, e3b_bonus)` for `env_idx`. Returns `(0.0, 0.0)` when tainted.
        """
        if tainted:
            return 0.0, 0.0

        x = np.asarray(feat_vec, dtype=np.float32)
        target_z = self._target_embed(x)

        # Forward pass on online RND predictor
        pre_h = x @ self.p_w1 + self.p_b1
        h = np.maximum(0.0, pre_h)
        pred_z = h @ self.p_w2 + self.p_b2
        diff = pred_z - target_z
        raw_rnd_err = float(np.mean(diff * diff))

        if update_predictor:
            # Running Welford update
            self._rnd_count += 1.0
            delta = raw_rnd_err - self._rnd_mean
            self._rnd_mean += delta / self._rnd_count
            self._rnd_m2 += delta * (raw_rnd_err - self._rnd_mean)

            # Analytical 1-step SGD update on predictor MSE
            grad_z = (2.0 / self.embed_dim) * diff
            grad_w2 = np.outer(h, grad_z)
            grad_h = (self.p_w2 @ grad_z) * (pre_h > 0.0).astype(np.float32)
            grad_w1 = np.outer(x, grad_h)

            self.p_w2 -= self.rnd_lr * grad_w2
            self.p_b2 -= self.rnd_lr * grad_z
            self.p_w1 -= self.rnd_lr * grad_w1
            self.p_b1 -= self.rnd_lr * grad_h

        rnd_std = float(np.sqrt(max(self._rnd_m2 / max(1.0, self._rnd_count), 1e-6)))
        rnd_bonus = float(np.clip(raw_rnd_err / rnd_std, 0.0, 5.0))

        # Sherman-Morrison episodic E3B bonus: b = z^T C^{-1} z, C^{-1} <- C^{-1} - (u u^T)/(1 + b)
        c_inv = self.cov_inv[env_idx]
        u = c_inv @ target_z
        quad = float(np.dot(target_z, u))
        e3b_bonus = float(np.clip(quad * self.e3b_ridge, 0.0, 5.0))
        self.cov_inv[env_idx] = c_inv - np.outer(u, u) / (1.0 + max(0.0, quad))

        return rnd_bonus, e3b_bonus
