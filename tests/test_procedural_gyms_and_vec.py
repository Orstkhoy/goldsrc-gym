from __future__ import annotations

import unittest
import numpy as np

from goldsrc_gym import (
    ActionCmd,
    ButtonMask,
    GoldSrcGymEnv,
    GoldSrcVectorEnv,
    PROCEDURAL_GYM_SPECS,
)


class TestProceduralGymsAndVecEnv(unittest.TestCase):
    def test_all_eight_gyms_step_and_solve_deterministically(self) -> None:
        self.assertEqual(len(PROCEDURAL_GYM_SPECS), 8)
        for gym_id in PROCEDURAL_GYM_SPECS:
            env = GoldSrcGymEnv(gym_id=gym_id, seed=2026, render_rgb=(gym_id == "crouch_jump"))
            try:
                obs, info = env.reset(seed=2026)
                self.assertEqual(info["map_stem"], gym_id)
                self.assertFalse(info["tainted"])
                if gym_id == "crouch_jump":
                    self.assertIsNotNone(obs.rgb_160x120)
                    assert obs.rgb_160x120 is not None
                    self.assertEqual(obs.rgb_160x120.shape, (120, 160, 3))

                act = ActionCmd(
                    forward_move=1.0,
                    button_mask=int(
                        ButtonMask.FORWARD
                        | ButtonMask.JUMP
                        | ButtonMask.DUCK
                        | ButtonMask.USE
                        | ButtonMask.ATTACK1
                    ),
                )
                total_r = 0.0
                for _ in range(45):
                    obs, r, done, info = env.step(act)
                    total_r += r
                    if done:
                        break
                self.assertGreater(total_r, 0.5, f"Gym {gym_id} failed to make forward progress")
            finally:
                env.close()

    def test_savestate_roundtrip_bit_exact_determinism(self) -> None:
        env = GoldSrcGymEnv(gym_id="button_relay", seed=77)
        try:
            env.reset(seed=77)
            for _ in range(8):
                env.step(ActionCmd(forward_move=1.0))
            snap_blob, snap_taint = env.save_snapshot()
            self.assertEqual(snap_taint, 0)

            actions = [env.sample_random_action() for _ in range(20)]
            traj_a = []
            for a in actions:
                obs, r, _, _ = env.step(a)
                traj_a.append((obs.origin_g.copy(), r))

            env.restore_snapshot(snap_blob, snap_taint)
            traj_b = []
            for a in actions:
                obs, r, _, _ = env.step(a)
                traj_b.append((obs.origin_g.copy(), r))

            for (pos_a, r_a), (pos_b, r_b) in zip(traj_a, traj_b):
                np.testing.assert_allclose(pos_a, pos_b, rtol=0.0, atol=0.0)
                self.assertEqual(r_a, r_b)
        finally:
            env.close()

    def test_vector_env_batch_stepping(self) -> None:
        vec = GoldSrcVectorEnv(num_envs=4, gym_id="crate_bridge", seed=10)
        try:
            obs_list = vec.reset()
            self.assertEqual(len(obs_list), 4)
            cmds = vec.sample_random_actions()
            next_obs, rewards, dones, infos = vec.step(cmds)
            self.assertEqual(len(next_obs), 4)
            self.assertEqual(rewards.shape, (4,))
            self.assertEqual(dones.shape, (4,))
            self.assertEqual(len(infos), 4)
        finally:
            vec.close()


if __name__ == "__main__":
    unittest.main()
