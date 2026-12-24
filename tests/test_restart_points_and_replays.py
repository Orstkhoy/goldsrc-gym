"""Regression tests: finished states are never restart points, and exported bugs replay from their file."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from goldsrc_gym import ActionCmd, FaultInjectionConfig, GoldSrcGymEnv, GoldSrcVectorEnv, PROCEDURAL_GYM_SPECS
from goldsrc_gym.agents.trainer import CampaignRLTrainer, TrainerConfig
from goldsrc_gym.envs import replay_bug_bundle


class TestRestartPointsAndReplays(unittest.TestCase):
    def test_finished_states_are_never_stored_as_restart_points(self) -> None:
        stored = 0
        for gym_id, spec in PROCEDURAL_GYM_SPECS.items():
            vec = GoldSrcVectorEnv(num_envs=4, gym_id=gym_id, seed=1)
            self.addCleanup(vec.close)
            trainer = CampaignRLTrainer(vec, TrainerConfig(iterations=8, steps_per_iter=64, seed=1))
            trainer.train()
            stored += len(trainer.frontier)
            while len(trainer.frontier):
                cell = trainer.frontier.sample_frontier()
                self.assertLess(json.loads(cell.snapshot_bytes)["pos"][0], spec.goal_x_g, gym_id)
                del trainer.frontier._entries[cell.cell_key]
        self.assertGreater(stored, 0)

    def test_restore_brings_back_the_room_identity(self) -> None:
        a = GoldSrcGymEnv(gym_id="crate_bridge", seed=3)
        b = GoldSrcGymEnv(gym_id="button_relay", seed=4)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        a.reset(seed=3)
        _, _, _, info_a = a.step(ActionCmd())
        blob, _ = a.save_snapshot()
        b.restore_snapshot(blob)
        tel = b.shm.read_oracle_telemetry()
        self.assertEqual(tel.spatial_cell_hash, info_a["cell_key"])
        self.assertEqual(b.shm.slot.episode_seed, 3)

    def test_every_exported_bug_replays_from_its_own_file(self) -> None:
        cases = {
            "button_relay": FaultInjectionConfig(inject_dead_button=True),
            "ally_scanner_escort": FaultInjectionConfig(inject_npc_stuck_teleport=True),
            "moving_tram": FaultInjectionConfig(inject_platform_slip=True),
            "tactical_arena": FaultInjectionConfig(inject_vanished_dropped_gun=True),
        }
        seeds_seen = set()
        for gym_id, faults in cases.items():
            for seed in range(3):
                with tempfile.TemporaryDirectory() as tmp:
                    vec = GoldSrcVectorEnv(num_envs=4, gym_id=gym_id, seed=seed, faults=faults)
                    cfg = TrainerConfig(iterations=8, steps_per_iter=64, seed=seed, repro_dir=pathlib.Path(tmp))
                    try:
                        CampaignRLTrainer(vec, cfg).train()
                    finally:
                        vec.close()
                    bundles = list(pathlib.Path(tmp).glob("*.json"))
                    self.assertTrue(bundles, f"{gym_id} seed {seed} exported nothing")
                    for path in bundles:
                        seeds_seen.add(json.loads(path.read_text(encoding="utf-8"))["seed"] - seed)
                        self.assertTrue(replay_bug_bundle(path), f"{gym_id} seed {seed}: {path.name}")
        self.assertGreater(len(seeds_seen), 1, "bugs from workers other than the first must be covered")


if __name__ == "__main__":
    unittest.main()
