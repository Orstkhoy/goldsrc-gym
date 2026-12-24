"""
Rank 5 — OpenAI `VPT`-Style Inverse Dynamics Model (IDM) Interface.

Infers pseudo-`ActionCmd` labels from consecutive unlabeled playthrough frames `(f_{t-1}, f_t, f_{t+1})`
to warm-start RL policies with human locomotion and camera control priors.
"""

from __future__ import annotations

import numpy as np
from goldsrc_gym.types import ActionCmd, ButtonMask


class HeuristicOpticalFlowIDM:
    """
    Zero-dependency baseline IDM estimating yaw/pitch turns and forward movement
    from consecutive grayscale/RGB frames (replaceable with a trained PyTorch VPT model).
    """

    def predict_action(self, prev_rgb: np.ndarray, next_rgb: np.ndarray) -> ActionCmd:
        a = np.asarray(prev_rgb, dtype=np.float32).mean(axis=-1) / 255.0
        b = np.asarray(next_rgb, dtype=np.float32).mean(axis=-1) / 255.0
        if a.shape != b.shape or a.ndim != 2:
            raise ValueError("prev_rgb and next_rgb must have identical HxWx3 shapes")

        # Horizontal & vertical centroid shift proxy for camera pan & forward expansion
        gx = float(np.mean(b[:, 1:] - a[:, :-1]))
        gy = float(np.mean(b[1:, :] - a[:-1, :]))
        motion = float(np.mean(np.abs(b - a)))

        forward = 1.0 if motion > 0.015 else 0.0
        buttons = int(ButtonMask.FORWARD) if forward > 0.0 else 0
        return ActionCmd(
            forward_move=forward,
            side_move=0.0,
            delta_yaw_deg=float(np.clip(gx * 90.0, -25.0, 25.0)),
            delta_pitch_deg=float(np.clip(gy * 60.0, -15.0, 15.0)),
            button_mask=buttons,
        )
