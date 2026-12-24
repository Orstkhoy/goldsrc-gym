"""
Rank 5 — Untracked Local Cache Ingestion for Playthrough Video Priors.

Encodes RGB video frame sequences into compact `.npz` latent milestone caches
under `~/.cache/goldsrc-gym/videos/` (never inside the Git repository) and loads
them safely with `allow_pickle=False` per `SECURITY.md`.
"""

from __future__ import annotations

import hashlib
import pathlib
import numpy as np

from goldsrc_gym.video_priors.speedrun_filter import SpeedrunCheckResult, check_casual_longplay_pacing
from goldsrc_gym.video_priors.vip_rayclip import CrossModalRayClipSpace


def default_video_cache_dir() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym" / "videos"


def encode_frames_to_cache(
    frames_rgb: np.ndarray,
    *,
    clip_label: str,
    cache_dir: pathlib.Path | None = None,
    stride: int = 4,
    bridge: CrossModalRayClipSpace | None = None,
) -> tuple[SpeedrunCheckResult, pathlib.Path | None]:
    """
    Validate pacing on `frames_rgb` `(T, H, W, 3)` and write L2-normalized milestone latents
    to an untracked `.npz` file if accepted.
    """
    arr = np.asarray(frames_rgb, dtype=np.uint8)
    if arr.ndim != 4 or arr.shape[0] < 5 or arr.shape[3] != 3:
        raise ValueError(f"Expected (T>=5, H, W, 3) uint8 video array, got {arr.shape}")

    diffs = np.mean(np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32)) / 255.0, axis=(1, 2, 3))
    pacing = check_casual_longplay_pacing(diffs)
    if not pacing.accepted:
        return pacing, None

    enc = bridge or CrossModalRayClipSpace()
    sampled = arr[:: max(1, int(stride))]
    latents = np.stack([enc.encode_rgb_frame(fr) for fr in sampled], axis=0)

    target_dir = (cache_dir or default_video_cache_dir()).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(clip_label.encode("utf-8")).hexdigest()[:12]
    safe_stem = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in clip_label)[:32]
    out_path = target_dir / f"{safe_stem}_{digest}.npz"

    np.savez_compressed(out_path, milestone_latents=latents, bridge_fingerprint=np.array(enc.fingerprint()))
    return pacing, out_path


def load_cached_video_latents(
    npz_path: pathlib.Path, *, bridge: CrossModalRayClipSpace | None = None
) -> np.ndarray:
    """
    Load milestone latents. With `bridge`, refuse latents that were encoded with other projections,
    because comparing them gives meaningless similarities.
    """
    resolved = pathlib.Path(npz_path).expanduser().resolve()
    with np.load(resolved, allow_pickle=False) as data:
        if bridge is not None:
            stored = str(data["bridge_fingerprint"]) if "bridge_fingerprint" in data.files else "unknown"
            if stored != bridge.fingerprint():
                raise ValueError(
                    f"{resolved.name} was encoded with different priors ({stored}, expected "
                    f"{bridge.fingerprint()}). Run `goldsrc-gym ingest-video` again with the same --priors."
                )
        return np.array(data["milestone_latents"], dtype=np.float32)
