"""Campaign environment and training, tested with a stand-in engine that needs no game files."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import textwrap
import unittest

import numpy as np

from goldsrc_gym import EngineWorkerConfig, EngineWorkerPool
from goldsrc_gym.agents import is_torch_available
from goldsrc_gym.agents.players import play, random_player
from goldsrc_gym.envs.campaign_env import (
    ACTION_SIZES,
    CampaignEnv,
    FORWARD,
    MEMORY_CELLS,
    MEMORY_SHAPE,
    SIDE,
    VIEW_SHAPE,
    YAW_DEG,
)

# A flat world: moves 16 units per tick, x >= 1000 is the next map, y <= -300 is deadly.
FLAT_WORLD = textwrap.dedent(
    """\
    import math, sys, time
    import numpy as np
    from goldsrc_gym.protocol import NamedSharedMemorySlot
    from goldsrc_gym.types import SlotFlags

    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if "=" in a)
    shm = NamedSharedMemorySlot(opts["qa-shm"], create=False)
    s = shm.buffer.slot
    READY = int(SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY)
    x = y = yaw = 0.0
    s.hud_scope_quads_drawn = 1
    s.map_stem = b"c1a0"
    s.slot_flags = READY
    end = time.perf_counter() + 60.0
    while time.perf_counter() < end:
        if s.req_seq == s.ack_seq:
            time.sleep(0.0002)
            continue
        if s.reset_requested:
            x = y = yaw = 0.0
        else:
            yaw += math.radians(s.delta_yaw_deg)
            d = 16.0 * s.step_ticks
            x += d * (s.forward_move * math.cos(yaw) + s.side_move * math.sin(yaw))
            y += d * (s.forward_move * math.sin(yaw) - s.side_move * math.cos(yaw))
        s.origin_g[0], s.origin_g[1] = x + 32.0, y + 32.0
        s.view_angles_deg[0] = math.degrees(yaw)
        s.health = 100
        s.map_stem = b"c1a1" if x >= 1000 else b"c1a0"
        s.slot_flags = READY | (int(SlotFlags.EPISODE_DONE) if y <= -300 else 0)
        s.ack_seq = s.req_seq
    """
)
STAY = [0, 0, 0, 0, 0]
AHEAD = [FORWARD.index(1.0), 0, 0, 0, 0]
RIGHT = [0, SIDE.index(1.0), 0, 0, 0]


class TestCampaignEnv(unittest.TestCase):
    def _env(self, num_envs: int = 1, episode_steps: int = 50) -> CampaignEnv:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = pathlib.Path(tmp.name) / "engine.py"
        script.write_text(FLAT_WORLD, encoding="utf-8")
        pool = EngineWorkerPool(num_envs, EngineWorkerConfig(custom_command=[sys.executable, str(script)]))
        env = CampaignEnv(pool, episode_steps=episode_steps, step_ticks=4)  # one cell per step
        self.addCleanup(env.close)
        return env

    def test_only_new_places_and_maps_are_rewarded(self) -> None:
        env = self._env()
        obs = env.reset()
        self.assertEqual(obs.view.shape, (1, *VIEW_SHAPE))
        self.assertEqual(env.step(np.array([STAY]))[1][0], 0.0)
        self.assertAlmostEqual(float(env.step(np.array([AHEAD]))[1][0]), env.rewards.new_cell, places=5)
        back = [FORWARD.index(-1.0), 0, 0, 0, 0]
        self.assertEqual(env.step(np.array([back]))[1][0], 0.0)

        rewards = [float(env.step(np.array([AHEAD]))[1][0]) for _ in range(20)]
        jackpot = env.rewards.new_map + env.rewards.new_cell
        self.assertEqual(sum(abs(r - jackpot) < 1e-4 for r in rewards), 1)

    def test_going_back_and_forth_between_maps_pays_once(self) -> None:
        env = self._env()
        env.reset()
        for _ in range(16):
            env.step(np.array([AHEAD]))
        back = [FORWARD.index(-1.0), 0, 0, 0, 0]
        later = [float(env.step(np.array([a]))[1][0]) for _ in range(4) for a in (back, AHEAD)]
        self.assertLess(max(later), env.rewards.new_map)

    def test_memory_map_turns_with_the_view(self) -> None:
        env = self._env()
        env.reset()
        for _ in range(3):
            obs = env.step(np.array([AHEAD]))[0]
        half = MEMORY_CELLS // 2
        self.assertTrue((obs.memory[0, 0, half : half + 4, half] > 0).all(), "visited cells lie behind")
        self.assertEqual(obs.memory[0, 0, half - 1, half], 0.0, "nothing visited ahead")

        left = [0, 0, YAW_DEG.index(30.0), 0, 0]
        for _ in range(3):
            obs = env.step(np.array([left]))[0]
        self.assertTrue((obs.memory[0, 0, half, half - 3 : half] > 0).all(), "after a left turn, the way back is left")
        self.assertEqual(float(obs.memory[0, 0, half, half + 1 :].sum()), 0.0)
        self.assertEqual(float(obs.memory[0, 0, half + 2 :, half].sum()), 0.0)

    def test_death_ends_the_episode_and_starts_a_fresh_one(self) -> None:
        env = self._env()
        env.reset()
        died = False
        for _ in range(8):
            obs, reward, dones, _ = env.step(np.array([RIGHT]))
            if dones[0]:
                died = True
                break
        self.assertTrue(died)
        self.assertLess(reward[0], 0.0)
        self.assertTrue(env.finished[-1].died)
        self.assertEqual(int((obs.memory > 0).sum()), 1, "memory is empty again apart from the start")

    def test_time_limit_finishes_every_player(self) -> None:
        env = self._env(num_envs=2, episode_steps=3)
        env.reset()
        flags = [env.step(np.array([AHEAD, STAY]))[3] for _ in range(3)]
        self.assertEqual(flags, [False, False, True])
        self.assertEqual([e.cells for e in env.finished], [4, 1])

    @unittest.skipUnless(is_torch_available(), "needs PyTorch")
    def test_training_learns_to_walk_away_and_survives_saving(self) -> None:
        from goldsrc_gym.agents import campaign_ppo as ppo

        env = self._env(num_envs=4, episode_steps=40)
        before = np.mean([e.cells for e in play(env, random_player(0), rounds=2)])
        policy = ppo.train_campaign(env, ppo.CampaignPpoConfig(total_steps=9600, rollout=40, minibatches=4, lr=1e-3))
        with tempfile.TemporaryDirectory() as tmp:
            loaded = ppo.load_policy(ppo.save_policy(policy, pathlib.Path(tmp) / "p.pt"))
        after = np.mean([e.cells for e in play(env, ppo.policy_player(loaded, 1), rounds=2)])
        self.assertGreater(after, before * 1.3)

    def test_action_table_matches_the_policy_sizes(self) -> None:
        self.assertEqual(ACTION_SIZES, (3, 3, 5, 3, 6))
        self.assertEqual(MEMORY_SHAPE[1], MEMORY_CELLS)


if __name__ == "__main__":
    unittest.main()
