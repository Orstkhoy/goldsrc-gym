"""Regression tests: what the agent sees must show where the obstacle is."""

from __future__ import annotations

import unittest

import numpy as np

from goldsrc_gym import ActionCmd, ButtonMask, GoldSrcGymEnv, PROCEDURAL_GYM_SPECS
from goldsrc_gym.agents.rnd_e3b import extract_policy_feature_vector

DO_EVERYTHING = ActionCmd(
    forward_move=1.0,
    button_mask=int(ButtonMask.FORWARD | ButtonMask.JUMP | ButtonMask.DUCK | ButtonMask.USE | ButtonMask.ATTACK1),
)


class TestVisibleObstacles(unittest.TestCase):
    def _env(self, gym_id: str) -> GoldSrcGymEnv:
        env = GoldSrcGymEnv(gym_id=gym_id, seed=1, render_rgb=True)
        self.addCleanup(env.close)
        return env

    def test_moving_the_obstacle_changes_what_the_agent_sees(self) -> None:
        for gym_id in PROCEDURAL_GYM_SPECS:
            with self.subTest(gym_id):
                env = self._env(gym_id)
                a, _ = env.reset(seed=1)
                x_a = env.simulator.obstacle_x
                b, _ = env.reset(seed=2)
                self.assertNotAlmostEqual(x_a, env.simulator.obstacle_x)
                self.assertFalse(np.array_equal(extract_policy_feature_vector(a), extract_policy_feature_vector(b)))
                self.assertFalse(np.array_equal(a.rgb_160x120, b.rgb_160x120))

    def test_obstacle_disappears_once_it_is_solved(self) -> None:
        for gym_id, spec in PROCEDURAL_GYM_SPECS.items():
            with self.subTest(gym_id):
                env = self._env(gym_id)
                obs, _ = env.reset(seed=1)
                self.assertIn(0x42, obs.ray_mat_entity)
                for _ in range(spec.max_episode_steps):
                    obs, _, done, _ = env.step(DO_EVERYTHING)
                    if done:
                        break
                self.assertGreater(obs.origin_g[0], env.simulator.obstacle_x)
                self.assertNotIn(0x42, obs.ray_mat_entity)

    def test_a_reset_room_looks_the_same_in_every_episode(self) -> None:
        env = self._env("button_relay")
        first, _ = env.reset(seed=1)
        for _ in range(60):
            if env.step(DO_EVERYTHING)[2]:
                break
        again, _ = env.reset(seed=1)
        np.testing.assert_array_equal(first.ray_mat_entity, again.ray_mat_entity)
        np.testing.assert_array_equal(first.ray_depth_q16, again.ray_depth_q16)


if __name__ == "__main__":
    unittest.main()
