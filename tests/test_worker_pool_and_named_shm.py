from __future__ import annotations

import pathlib
import sys
import tempfile
import textwrap
import unittest

from goldsrc_gym import (
    ActionCmd,
    ButtonMask,
    EngineWorkerConfig,
    EngineWorkerPool,
    NamedSharedMemorySlot,
)

MOCK_ENGINE_SCRIPT = textwrap.dedent(
    """\
    import sys, time
    from goldsrc_gym.protocol import NamedSharedMemorySlot
    from goldsrc_gym.types import SlotFlags

    shm_name = ""
    crash_on_step = -1
    for arg in sys.argv[1:]:
        if arg.startswith("--qa-shm="):
            shm_name = arg.split("=", 1)[1]
        elif arg.startswith("--crash-step="):
            crash_on_step = int(arg.split("=", 1)[1])

    shm = NamedSharedMemorySlot(shm_name, create=False)
    s = shm.buffer.slot
    s.map_stem = b"c1a0"
    s.health = 100
    s.slot_flags = int(SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY)

    steps_handled = 0
    last_seq = int(s.ack_seq)
    deadline = time.perf_counter() + 10.0
    try:
        while time.perf_counter() < deadline:
            req = int(s.req_seq)
            if req > last_seq:
                steps_handled += 1
                if crash_on_step > 0 and steps_handled == crash_on_step and int(s.reset_requested) == 0:
                    sys.exit(139)  # Simulate SIGSEGV / ASan abort
                if int(s.reset_requested) != 0:
                    s.origin_g[0] = 0.0
                    s.total_sim_ticks = 0
                else:
                    s.origin_g[0] = float(s.origin_g[0]) + float(s.forward_move) * 16.0
                    s.total_sim_ticks = int(s.total_sim_ticks) + int(s.step_ticks)
                    s.step_extrinsic_reward = 0.25
                s.spatial_cell_hash = int(abs(s.origin_g[0]) // 32.0) + 1
                last_seq = req
                s.ack_seq = req
            else:
                time.sleep(0.0005)
    finally:
        shm.close(unlink=False)
    """
)


class TestWorkerPoolAndNamedShm(unittest.TestCase):
    def test_named_shm_rejects_unsafe_names_and_shares_across_handles(self) -> None:
        with self.assertRaises(ValueError):
            NamedSharedMemorySlot("../escape_shm", create=True)

        owner = NamedSharedMemorySlot("gsr_test_named_slot_01", create=True)
        try:
            peer = NamedSharedMemorySlot("gsr_test_named_slot_01", create=False)
            try:
                owner.buffer.slot.health = 88
                self.assertEqual(peer.buffer.slot.health, 88)
            finally:
                peer.close(unlink=False)
        finally:
            owner.close(unlink=True)

    def test_engine_worker_pool_cross_process_lockstep_and_crash_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = pathlib.Path(tmp) / "mock_engine_worker.py"
            script_path.write_text(MOCK_ENGINE_SCRIPT, encoding="utf-8")

            # Crash on non-reset step 3 -> worker must emit L1_ENGINE_WORKER_CRASH and auto-respawn!
            cfg = EngineWorkerConfig(
                custom_command=[sys.executable, str(script_path), "--crash-step=3"],
                initial_map="c1a0",
                startup_timeout_s=4.0,
                step_timeout_s=2.0,
            )
            pool = EngineWorkerPool(num_envs=2, config=cfg, seed=99)
            try:
                obs_init = pool.reset()
                self.assertEqual(len(obs_init), 2)
                self.assertEqual(obs_init[0].health, 100)

                act = [
                    ActionCmd(forward_move=1.0, button_mask=int(ButtonMask.FORWARD)),
                    ActionCmd(forward_move=1.0, button_mask=int(ButtonMask.FORWARD)),
                ]
                # Step 1 (reset consumed step 1 inside mock, so this is step 2 -> clean)
                obs_1, rew_1, _, infos_1 = pool.step(act)
                self.assertGreater(obs_1[0].origin_g[0], 0.0)
                self.assertAlmostEqual(float(rew_1[0]), 0.25, places=4)
                self.assertEqual(len(infos_1[0]["findings"]), 0)

                # Step 2 (step 3 in mock -> exits with 139! WorkerPool catches crash & respawns!)
                obs_2, _, dones_2, infos_2 = pool.step(act)
                self.assertTrue(bool(dones_2[0]))
                self.assertTrue(infos_2[0]["tainted"])
                crash_rules = {f.rule_id for f in infos_2[0]["findings"]}
                self.assertIn("L1_ENGINE_WORKER_CRASH", crash_rules)
                self.assertGreaterEqual(len(infos_2[0]["trailing_trace"]), 2)

                # Step 3 after automatic respawn -> worker is healthy and stepping again!
                obs_3, rew_3, _, infos_3 = pool.step(act)
                self.assertGreater(obs_3[0].origin_g[0], 0.0)
                self.assertAlmostEqual(float(rew_3[0]), 0.25, places=4)
                self.assertFalse(infos_3[0]["tainted"])
            finally:
                pool.close()


if __name__ == "__main__":
    unittest.main()
