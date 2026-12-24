from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
import numpy as np

from goldsrc_gym import (
    ActionCmd,
    BugFinding,
    ButtonMask,
    GoldSrcGymEnv,
    bisect_action_trace,
    format_issue_bundle_json,
    format_issue_markdown,
)
from goldsrc_gym.video_priors import (
    CrossModalRayClipSpace,
    HeuristicOpticalFlowIDM,
    VideoProgressPotential,
    check_casual_longplay_pacing,
    encode_frames_to_cache,
    load_cached_video_latents,
)


class TestVideoPriorsAndTraceBisect(unittest.TestCase):
    def test_speedrun_filter_and_safe_npz_cache_roundtrip(self) -> None:
        # High-velocity bunnyhop/cut frames should be rejected
        speedrun_deltas = np.array([0.08, 0.42, 0.48, 0.51, 0.39, 0.45], dtype=np.float32)
        sr_res = check_casual_longplay_pacing(speedrun_deltas)
        self.assertFalse(sr_res.accepted)

        # Smooth casual walkthrough frames should encode cleanly to untracked cache
        rng = np.random.default_rng(123)
        base = rng.integers(60, 140, size=(1, 60, 80, 3), dtype=np.uint8)
        frames = np.clip(
            base.astype(np.int16) + np.arange(16, dtype=np.int16)[:, None, None, None] * 2,
            0,
            255,
        ).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            pacing, npz_path = encode_frames_to_cache(
                frames,
                clip_label="hl1_c1a0_longplay",
                cache_dir=pathlib.Path(tmp),
                stride=4,
            )
            self.assertTrue(pacing.accepted)
            self.assertIsNotNone(npz_path)
            assert npz_path is not None
            latents = load_cached_video_latents(npz_path)
            self.assertEqual(latents.shape, (4, 128))
            norms = np.linalg.norm(latents, axis=1)
            np.testing.assert_allclose(norms, np.ones(4), atol=1e-5)

            # Evaluate cross-modal RayGrid potential against cached RGB milestones
            bridge = CrossModalRayClipSpace()
            pot = VideoProgressPotential(latents, bridge=bridge)
            env = GoldSrcGymEnv(gym_id="crouch_jump", seed=3)
            try:
                obs, _ = env.reset(seed=3)
                phi = pot.potential(obs)
                self.assertGreaterEqual(phi, 0.0)
                self.assertLessEqual(phi, 1.0)
            finally:
                env.close()

            idm = HeuristicOpticalFlowIDM()
            pred_cmd = idm.predict_action(frames[0], frames[3])
            self.assertIsInstance(pred_cmd, ActionCmd)

    def test_ddmin_trace_bisector_and_zero_asset_exporter(self) -> None:
        # Construct a 40-step noisy trace where only USE followed by ATTACK2 triggers the bug
        noisy_trace = [ActionCmd(forward_move=0.5) for _ in range(18)]
        noisy_trace.append(ActionCmd(button_mask=int(ButtonMask.USE)))
        noisy_trace.extend(ActionCmd(side_move=0.2) for _ in range(12))
        noisy_trace.append(ActionCmd(button_mask=int(ButtonMask.ATTACK2)))
        noisy_trace.extend(ActionCmd(forward_move=-0.1) for _ in range(8))

        def reproduces(seq: list[ActionCmd]) -> bool:
            seen_use = False
            for c in seq:
                if c.button_mask & int(ButtonMask.USE):
                    seen_use = True
                elif seen_use and (c.button_mask & int(ButtonMask.ATTACK2)):
                    return True
            return False

        minimal = bisect_action_trace(noisy_trace, reproduces)
        self.assertEqual(len(minimal), 2)
        self.assertTrue(reproduces(minimal))

        finding = BugFinding(
            rule_id="L2_MISSING_SCOPE_HUD",
            layer=2,
            severity="medium",
            summary="Weapon is zoomed/scoped but zero sniper scope sprite quads were rendered",
            map_stem="de_dust2",
            map_crc32=0x9A8B7C6D,
            sim_tick=480,
            origin_g=(-1978.0, 1751.0, 68.0),
            view_angles_deg=(90.0, 0.0),
            taint_flags=0,
            details={"hud_scope_quads": 0},
        )
        md = format_issue_markdown(finding, seed=42, minimal_trace=minimal)
        js = json.loads(format_issue_bundle_json(finding, seed=42, minimal_trace=minimal))
        self.assertIn("L2_MISSING_SCOPE_HUD", md)
        self.assertIn("setpos -1978.0 1751.0 68.0", md)
        self.assertEqual(js["minimal_trace_len"], 2)


if __name__ == "__main__":
    unittest.main()
