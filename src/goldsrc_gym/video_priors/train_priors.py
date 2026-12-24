"""
Rank 5 — Self-Supervised Training for `VPT` Inverse Dynamics & `VIP + RayCLIP` Alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
import pathlib
import numpy as np

from goldsrc_gym.types import ActionCmd, ButtonMask, Observation, RAY_H, RAY_W
from goldsrc_gym.video_priors.vip_rayclip import (
    CrossModalRayClipSpace,
    LATENT_DIM,
    RGB_FEAT_DIM,
    extract_rgb_structural_descriptor,
)


def _batch_rgb_descriptors(rgb_batch: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb_batch, dtype=np.float32)
    return np.stack([extract_rgb_structural_descriptor(frame) for frame in arr], axis=0)


def apply_video_domain_randomization(
    rgb_frames: np.ndarray,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate YouTube/streamer FOV crops, gamma shifts, and compression noise."""
    arr = np.asarray(rgb_frames, dtype=np.float32)
    gamma = float(rng.uniform(0.82, 1.22))
    gain = float(rng.uniform(0.90, 1.10))
    noisy = np.power(np.clip(arr / 255.0, 1e-4, 1.0), gamma) * gain
    noisy += rng.normal(0.0, 0.012, size=noisy.shape).astype(np.float32)
    return np.clip(noisy * 255.0, 0.0, 255.0).astype(np.uint8)


@dataclass(slots=True)
class TrainedVideoPriors:
    ray_proj: np.ndarray  # (2304, D)
    rgb_proj: np.ndarray  # (196, D)
    idm_weights: np.ndarray  # (393, 6)
    mean_alignment_cosine: float

    def to_rayclip_space(self) -> CrossModalRayClipSpace:
        space = CrossModalRayClipSpace(latent_dim=self.ray_proj.shape[1])
        space.ray_proj = self.ray_proj.astype(np.float32).copy()
        space.rgb_proj = self.rgb_proj.astype(np.float32).copy()
        return space

    def predict_action(self, prev_rgb: np.ndarray, next_rgb: np.ndarray) -> ActionCmd:
        f0 = extract_rgb_structural_descriptor(prev_rgb)
        f1 = extract_rgb_structural_descriptor(next_rgb)
        x = np.concatenate([f0, f1 - f0, np.array([1.0], dtype=np.float32)])
        out = x @ self.idm_weights
        fwd = float(np.clip(out[0], -1.0, 1.0))
        side = float(np.clip(out[1], -1.0, 1.0))
        dyaw = float(np.clip(out[2] * 25.0, -45.0, 45.0))
        dpitch = float(np.clip(out[3] * 15.0, -30.0, 30.0))
        btns = 0
        if fwd > 0.25:
            btns |= int(ButtonMask.FORWARD)
        if out[4] > 0.5:
            btns |= int(ButtonMask.JUMP)
        if out[5] > 0.5:
            btns |= int(ButtonMask.USE)
        return ActionCmd(
            forward_move=fwd,
            side_move=side,
            delta_yaw_deg=dyaw,
            delta_pitch_deg=dpitch,
            button_mask=btns,
        )

    def save_npz(self, path: pathlib.Path) -> pathlib.Path:
        out = pathlib.Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            ray_proj=self.ray_proj.astype(np.float32),
            rgb_proj=self.rgb_proj.astype(np.float32),
            idm_weights=self.idm_weights.astype(np.float32),
            mean_alignment_cosine=np.array([self.mean_alignment_cosine], dtype=np.float32),
        )
        return out

    @classmethod
    def load_npz(cls, path: pathlib.Path) -> TrainedVideoPriors:
        resolved = pathlib.Path(path).expanduser().resolve()
        with np.load(resolved, allow_pickle=False) as data:
            return cls(
                ray_proj=np.array(data["ray_proj"], dtype=np.float32),
                rgb_proj=np.array(data["rgb_proj"], dtype=np.float32),
                idm_weights=np.array(data["idm_weights"], dtype=np.float32),
                mean_alignment_cosine=float(data["mean_alignment_cosine"][0]),
            )


def fit_video_priors_from_transitions(
    prev_obs: list[Observation],
    actions: list[ActionCmd],
    next_obs: list[Observation],
    *,
    latent_dim: int = LATENT_DIM,
    ridge_alpha: float = 1e-3,
    domain_randomize: bool = True,
    seed: int = 2026,
) -> TrainedVideoPriors:
    if len(prev_obs) < 8 or len(prev_obs) != len(actions) or len(prev_obs) != len(next_obs):
        raise ValueError("Need >= 8 aligned (prev_obs, actions, next_obs) transitions")

    rng = np.random.default_rng(seed)
    prev_rgbs, next_rgbs, ray_vecs = [], [], []

    for o0, o1 in zip(prev_obs, next_obs):
        if o0.rgb_160x120 is None or o1.rgb_160x120 is None:
            raise ValueError("Observations passed to fit_video_priors_from_transitions must include rgb_160x120")
        r0 = apply_video_domain_randomization(o0.rgb_160x120, rng=rng) if domain_randomize else o0.rgb_160x120
        r1 = apply_video_domain_randomization(o1.rgb_160x120, rng=rng) if domain_randomize else o1.rgb_160x120
        prev_rgbs.append(r0)
        next_rgbs.append(r1)
        inv_d = 1.0 - (o0.ray_depth_q16.astype(np.float32).reshape(RAY_H * RAY_W) / 65535.0)
        ray_vecs.append(inv_d)

    X_ray = np.stack(ray_vecs, axis=0)  # (N, 2304)
    F_rgb0 = _batch_rgb_descriptors(np.stack(prev_rgbs, axis=0))  # (N, 196)
    F_rgb1 = _batch_rgb_descriptors(np.stack(next_rgbs, axis=0))  # (N, 196)

    # Project RGB onto top right-singular subspace of size `latent_dim`
    _, _, vt_rgb = np.linalg.svd(F_rgb0, full_matrices=True)
    if latent_dim <= RGB_FEAT_DIM:
        rgb_proj = vt_rgb[:latent_dim, :].T.astype(np.float32)
    else:
        extra = rng.normal(0.0, 0.05, size=(RGB_FEAT_DIM, latent_dim - RGB_FEAT_DIM)).astype(np.float32)
        rgb_proj = np.concatenate([vt_rgb.T.astype(np.float32), extra], axis=1)

    Z_target = F_rgb0 @ rgb_proj
    Z_target = Z_target / np.maximum(np.linalg.norm(Z_target, axis=1, keepdims=True), 1e-6)

    gram_ray = X_ray @ X_ray.T + float(ridge_alpha) * np.eye(X_ray.shape[0], dtype=np.float32)
    ray_proj = (X_ray.T @ np.linalg.solve(gram_ray, Z_target)).astype(np.float32)

    Z_pred = X_ray @ ray_proj
    Z_pred_unit = Z_pred / np.maximum(np.linalg.norm(Z_pred, axis=1, keepdims=True), 1e-6)
    mean_cos = float(np.mean(np.sum(Z_pred_unit * Z_target, axis=1)))

    ones = np.ones((F_rgb0.shape[0], 1), dtype=np.float32)
    X_idm = np.concatenate([F_rgb0, F_rgb1 - F_rgb0, ones], axis=1)
    Y_idm = np.zeros((len(actions), 6), dtype=np.float32)
    for idx, act in enumerate(actions):
        Y_idm[idx, 0] = act.forward_move
        Y_idm[idx, 1] = act.side_move
        Y_idm[idx, 2] = act.delta_yaw_deg / 25.0
        Y_idm[idx, 3] = act.delta_pitch_deg / 15.0
        Y_idm[idx, 4] = 1.0 if (act.button_mask & int(ButtonMask.JUMP)) else 0.0
        Y_idm[idx, 5] = 1.0 if (act.button_mask & int(ButtonMask.USE)) else 0.0

    xtx = X_idm.T @ X_idm + 1e-2 * np.eye(X_idm.shape[1], dtype=np.float32)
    idm_weights = np.linalg.solve(xtx, X_idm.T @ Y_idm).astype(np.float32)

    return TrainedVideoPriors(
        ray_proj=ray_proj,
        rgb_proj=rgb_proj,
        idm_weights=idm_weights,
        mean_alignment_cosine=mean_cos,
    )
