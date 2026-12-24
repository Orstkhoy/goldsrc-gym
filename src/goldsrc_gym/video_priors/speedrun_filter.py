"""
Rank 5 — Speedrun Anomaly Filter for Playthrough Video Priors.

Rejects speedrun clips (800+ ups bunnyhop bursts, grenade/tripmine boosts,
trigger-skipping cut-scenes) so QA learning policies train on casual human pacing.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True, slots=True)
class SpeedrunCheckResult:
    accepted: bool
    reason: str
    p95_optical_flow: float
    spike_ratio: float


def check_casual_longplay_pacing(
    frame_deltas_l1: np.ndarray,
    *,
    max_p95_delta: float = 0.28,
    max_spike_ratio: float = 4.5,
) -> SpeedrunCheckResult:
    """
    Evaluate normalized inter-frame L1/optical-flow magnitudes `frame_deltas_l1` in `[0, 1]`.
    """
    arr = np.asarray(frame_deltas_l1, dtype=np.float32).reshape(-1)
    if arr.size < 4:
        return SpeedrunCheckResult(False, "Clip too short (< 4 frame transitions)", 0.0, 0.0)

    median = float(max(np.median(arr), 1e-4))
    p95 = float(np.percentile(arr, 95.0))
    peak = float(np.max(arr))
    spike_ratio = peak / median

    if p95 > max_p95_delta:
        return SpeedrunCheckResult(
            accepted=False,
            reason=f"Rejected probable speedrun: p95 motion {p95:.3f} > {max_p95_delta:.3f}",
            p95_optical_flow=p95,
            spike_ratio=spike_ratio,
        )
    if spike_ratio > max_spike_ratio and peak > 0.35:
        return SpeedrunCheckResult(
            accepted=False,
            reason=f"Rejected probable boost/cut skip: spike ratio {spike_ratio:.2f}x",
            p95_optical_flow=p95,
            spike_ratio=spike_ratio,
        )
    return SpeedrunCheckResult(
        accepted=True,
        reason="Casual walkthrough pacing verified",
        p95_optical_flow=p95,
        spike_ratio=spike_ratio,
    )
