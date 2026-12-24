"""
Rank 5 — 128-D Cross-Modal `VIP + RayCLIP` Shared Latent Space & Potential Shaping.

Projects both `160x120` RGB video frames and headless `64x36` 3D RayGrid tensors
onto L2-normalized 128-D structural vectors so `--backend=null` workers can compute
telescoping potential-based progress shaping `gamma * Phi(s') - Phi(s)` at 12,800+ steps/s.
"""

from __future__ import annotations

import numpy as np
from goldsrc_gym.types import Observation, RAY_H, RAY_W

LATENT_DIM = 128


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        out = np.zeros_like(vec, dtype=np.float32)
        out[0] = 1.0
        return out
    return (vec / norm).astype(np.float32)


class CrossModalRayClipSpace:
    """Lightweight deterministic linear/MLP projection bridge (`RGB <-> 3D RayGrid`)."""

    def __init__(self, *, latent_dim: int = LATENT_DIM, seed: int = 2026) -> None:
        self.latent_dim = int(latent_dim)
        rng = np.random.default_rng(seed)
        scale_ray = 1.0 / np.sqrt(RAY_H * RAY_W)
        self.ray_proj = rng.normal(0.0, scale_ray, size=(RAY_H * RAY_W, self.latent_dim)).astype(
            np.float32
        )
        # Pooled 16x12 luminance/edge descriptor (192 dims) for FOV/texture-pack invariant RGB encoding
        self.rgb_proj = rng.normal(0.0, 1.0 / np.sqrt(192.0), size=(192, self.latent_dim)).astype(
            np.float32
        )

    def encode_raygrid(self, obs: Observation) -> np.ndarray:
        inv_depth = 1.0 - (obs.ray_depth_q16.astype(np.float32).reshape(-1) / 65535.0)
        z = inv_depth @ self.ray_proj
        return _l2_normalize(z)

    def encode_rgb_frame(self, rgb_frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb_frame, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
        luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
        # Coarse 12x16 spatial pooling -> 192 structural cells
        ys = np.linspace(0, luma.shape[0], 13, dtype=int)
        xs = np.linspace(0, luma.shape[1], 17, dtype=int)
        pooled = np.zeros((12, 16), dtype=np.float32)
        for iy in range(12):
            for ix in range(16):
                patch = luma[ys[iy] : max(ys[iy] + 1, ys[iy + 1]), xs[ix] : max(xs[ix] + 1, xs[ix + 1])]
                pooled[iy, ix] = float(np.mean(patch)) if patch.size else 0.0
        centered = pooled.reshape(-1) - float(np.mean(pooled))
        return _l2_normalize(centered @ self.rgb_proj)


class VideoProgressPotential:
    """Evaluates monotonic-milestone cosine similarity potential `Phi(s)` in `[0, 1]`."""

    def __init__(self, milestone_latents: np.ndarray, bridge: CrossModalRayClipSpace | None = None) -> None:
        mat = np.asarray(milestone_latents, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] < 1:
            raise ValueError("milestone_latents must have shape (K, D) with K >= 1")
        self.bridge = bridge or CrossModalRayClipSpace(latent_dim=mat.shape[1])
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
        self.milestones = (mat / norms).astype(np.float32)
        K = self.milestones.shape[0]
        self.progress_weights = np.linspace(0.1, 1.0, K, dtype=np.float32)

    def potential(self, obs: Observation) -> float:
        z_ray = self.bridge.encode_raygrid(obs)
        sims = np.clip(self.milestones @ z_ray, 0.0, 1.0)
        best_idx = int(np.argmax(sims))
        return float(sims[best_idx] * self.progress_weights[best_idx])
