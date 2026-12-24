from __future__ import annotations

import pathlib
import tempfile
import unittest
import numpy as np

from goldsrc_gym import (
    CampaignRLTrainer,
    FaultInjectionConfig,
    GoldSrcGymEnv,
    GoldSrcVectorEnv,
    RndE3bCuriosity,
    TrainerConfig,
    evaluate_checkpoint,
)
from goldsrc_gym.agents.rnd_e3b import extract_policy_feature_vector
from goldsrc_gym.cli import main as cli_main
from goldsrc_gym.video_priors import (
    TrainedVideoPriors,
    encode_frames_to_cache,
    fit_video_priors_from_transitions,
)


class TestTrainerRndE3bAndPriors(unittest.TestCase):
    def test_rnd_and_sherman_morrison_e3b_decay_and_taint_freeze(self) -> None:
        env = GoldSrcGymEnv(gym_id="crouch_jump", seed=11)
        try:
            obs, _ = env.reset(seed=11)
            feat = extract_policy_feature_vector(obs)
            self.assertEqual(feat.shape, (76,))

            cur = RndE3bCuriosity(num_envs=1, seed=11)
            # Tainted step must return (0, 0) and leave covariance untouched
            cov_before = cur.cov_inv[0].copy()
            r_taint, e_taint = cur.step_worker(0, feat, tainted=True)
            self.assertEqual((r_taint, e_taint), (0.0, 0.0))
            np.testing.assert_allclose(cur.cov_inv[0], cov_before)

            # Repeated visits to identical state must strictly reduce E3B elliptical bonus
            _, e1 = cur.step_worker(0, feat, tainted=False)
            _, e2 = cur.step_worker(0, feat, tainted=False)
            _, e3 = cur.step_worker(0, feat, tainted=False)
            self.assertGreater(e1, e2)
            self.assertGreater(e2, e3)
        finally:
            env.close()

    def test_fit_video_priors_and_safe_npz_serialization(self) -> None:
        env = GoldSrcGymEnv(gym_id="button_relay", seed=55, render_rgb=True)
        prev_obs, actions, next_obs = [], [], []
        try:
            obs, _ = env.reset(seed=55)
            for _ in range(24):
                act = env.sample_random_action()
                nxt, _, done, _ = env.step(act)
                prev_obs.append(obs)
                actions.append(act)
                next_obs.append(nxt)
                obs = nxt
                if done:
                    obs, _ = env.reset()
        finally:
            env.close()

        priors = fit_video_priors_from_transitions(prev_obs, actions, next_obs, seed=55)
        self.assertGreater(priors.mean_alignment_cosine, 0.65)

        with tempfile.TemporaryDirectory() as tmp:
            p_path = pathlib.Path(tmp) / "priors.npz"
            priors.save_npz(p_path)
            loaded = TrainedVideoPriors.load_npz(p_path)
            self.assertAlmostEqual(loaded.mean_alignment_cosine, priors.mean_alignment_cosine, places=5)
            assert prev_obs[0].rgb_160x120 is not None and next_obs[0].rgb_160x120 is not None
            pred_cmd = loaded.predict_action(prev_obs[0].rgb_160x120, next_obs[0].rgb_160x120)
            self.assertGreaterEqual(pred_cmd.forward_move, -1.0)
            self.assertLessEqual(pred_cmd.forward_move, 1.0)

    def test_campaign_rl_trainer_end_to_end_with_video_priors_and_bug_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)

            # 1. Create a cached casual video prior + trained RayCLIP priors
            rng = np.random.default_rng(7)
            base = rng.integers(70, 130, size=(1, 60, 80, 3), dtype=np.uint8)
            frames = np.clip(
                base.astype(np.int16) + np.arange(12, dtype=np.int16)[:, None, None, None] * 2,
                0,
                255,
            ).astype(np.uint8)
            priors_out = tmp_dir / "cli_priors.npz"
            self.assertEqual(cli_main(["train-priors", "--episodes-per-gym", "1", "--out", str(priors_out)]), 0)
            bridge = TrainedVideoPriors.load_npz(priors_out).to_rayclip_space()
            _, vid_npz = encode_frames_to_cache(frames, clip_label="c1a0_ref", cache_dir=tmp_dir, bridge=bridge)
            self.assertIsNotNone(vid_npz)

            # 2. Train on a chamber with an injected Layer-2 emissive crate bug (#109)
            vec = GoldSrcVectorEnv(
                num_envs=3,
                gym_id="crate_bridge",
                seed=2026,
                faults=FaultInjectionConfig(inject_emissive_crate_hdr=True),
            )
            ckpt_path = tmp_dir / "policy_ckpt.npz"
            repro_dir = tmp_dir / "repros"
            try:
                trainer = CampaignRLTrainer(
                    vec,
                    TrainerConfig(
                        iterations=4,
                        steps_per_iter=20,
                        seed=2026,
                        video_latents_npz=vid_npz,
                        priors_npz=priors_out,
                        checkpoint_out=ckpt_path,
                        repro_dir=repro_dir,
                    ),
                )
                summary = trainer.train()
                self.assertEqual(summary.iterations_completed, 4)
                self.assertEqual(summary.total_agent_steps, 4 * 20 * 3)
                self.assertTrue(ckpt_path.exists())
                self.assertTrue(any(b.rule_id == "L2_FALSE_EMISSIVE_HDR" for b in summary.bugs_discovered))
                self.assertGreaterEqual(len(summary.exported_repro_files), 2)
            finally:
                vec.close()

            # 3. Evaluate saved checkpoint
            eval_res = evaluate_checkpoint(ckpt_path, gym_id="crate_bridge", episodes=2, seed=2026)
            self.assertEqual(eval_res["episodes"], 2)

            # 4. Smoke-test CLI entrypoints (train, eval)
            cli_ckpt = tmp_dir / "cli_policy.npz"
            self.assertEqual(
                cli_main(
                    [
                        "train",
                        "--gym",
                        "crouch_jump",
                        "--workers",
                        "2",
                        "--iterations",
                        "2",
                        "--steps-per-iter",
                        "12",
                        "--priors",
                        str(priors_out),
                        "--video-latents",
                        str(vid_npz),
                        "--checkpoint-out",
                        str(cli_ckpt),
                        "--repro-dir",
                        str(tmp_dir / "cli_repros"),
                    ]
                ),
                0,
            )
            self.assertEqual(cli_main(["eval", str(cli_ckpt), "--gym", "crouch_jump", "--episodes", "2"]), 0)


if __name__ == "__main__":
    unittest.main()
