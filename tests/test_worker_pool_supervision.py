"""Regression tests for `EngineWorkerPool`: worker output, launch options, parallel stepping, restarts."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import textwrap
import unittest

import numpy as np

from goldsrc_gym import ActionCmd, EngineWorkerConfig, EngineWorkerPool
from goldsrc_gym.agents.rollout_buffer import RecurrentRolloutBuffer
from goldsrc_gym.agents.trainer import CampaignRLTrainer, RecurrentNumpyPpoPolicy, TrainerConfig
from goldsrc_gym.envs.worker_pool import EngineWorkerHandle, split_game_dir

MOCK = textwrap.dedent(
    """\
    import pathlib, sys, time
    from goldsrc_gym.protocol import NamedSharedMemorySlot
    from goldsrc_gym.types import SlotFlags

    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    state = pathlib.Path(opts["state"])
    name = opts["qa-shm"]
    me = name.split("_")[2]  # gsr_qa_w<idx>_...
    launches = state / f"launches_{me}"
    count = int(launches.read_text()) + 1 if launches.exists() else 1
    launches.write_text(str(count))
    if opts.get("dies-for-good") == me and count > 1:
        print("cannot start again")
        sys.exit(7)

    shm = NamedSharedMemorySlot(name, create=False)
    s = shm.buffer.slot
    s.map_stem = b"c1a0"
    s.slot_flags = int(SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY)
    steps, resets, deadline = 0, 0, time.perf_counter() + 30.0
    while time.perf_counter() < deadline:
        if int(s.req_seq) == int(s.ack_seq):
            time.sleep(0.0002)
            continue
        if int(s.reset_requested) == 0:
            steps += 1
            sys.stdout.write("x" * int(opts.get("chatter", 0)))
            sys.stdout.flush()
            if opts.get("dies-for-good") == me or opts.get("dies-once") == me and count == 1:
                print("AddressSanitizer: boom", flush=True)
                sys.exit(139)
            peers = int(opts.get("rendezvous", 0))
            if peers:  # answer only once every worker has received this step
                (state / f"step{steps}_{me}").touch()
                while len(list(state.glob(f"step{steps}_*"))) < peers and time.perf_counter() < deadline:
                    time.sleep(0.001)
        else:
            resets += 1
            if "dies-on-reset" in opts and count == 1 and resets == int(opts["dies-on-reset"]):
                sys.exit(134)
        if "one-step-episodes" in opts and int(s.reset_requested) == 0:
            s.slot_flags = int(s.slot_flags) | int(SlotFlags.EPISODE_DONE)
        s.total_sim_ticks = steps
        s.ack_seq = s.req_seq
    """
)


class TestWorkerPoolSupervision(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        (self.dir / "mock.py").write_text(MOCK, encoding="utf-8")

    def _pool(self, num_envs: int, *opts: str, step_timeout_s: float = 5.0) -> EngineWorkerPool:
        cfg = EngineWorkerConfig(
            custom_command=[sys.executable, str(self.dir / "mock.py"), f"--state={self.dir}", *opts],
            startup_timeout_s=20.0,
            step_timeout_s=step_timeout_s,
        )
        pool = EngineWorkerPool(num_envs, cfg, seed=5)
        self.addCleanup(pool.close)
        return pool

    def test_worker_that_prints_a_lot_is_not_reported_as_crashed(self) -> None:
        pool = self._pool(1, "--chatter=65536", step_timeout_s=2.0)
        pool.reset()
        for _ in range(12):  # 768 KiB, far more than any OS pipe holds
            _, _, _, infos = pool.step([ActionCmd()])
            self.assertEqual(infos[0]["findings"], [])

    def test_all_workers_step_at_the_same_time(self) -> None:
        pool = self._pool(3, "--rendezvous=3", step_timeout_s=3.0)
        pool.reset()
        for _ in range(3):
            _, _, _, infos = pool.step([ActionCmd()] * 3)
            self.assertEqual([i["findings"] for i in infos], [[], [], []])

    def test_crash_keeps_engine_output_out_of_the_finding(self) -> None:
        pool = self._pool(1, "--dies-once=w0")
        pool.reset()
        _, _, dones, infos = pool.step([ActionCmd()])
        self.assertTrue(dones[0])
        self.assertIn("AddressSanitizer: boom", infos[0]["worker_output"])
        self.assertNotIn("boom", repr(infos[0]["findings"]))
        _, _, _, infos = pool.step([ActionCmd()])
        self.assertEqual(infos[0]["findings"], [])
        self.assertEqual(pool.disabled_workers, [])

    def test_crash_while_resetting_is_reported(self) -> None:
        pool = self._pool(1, "--one-step-episodes=1", "--dies-on-reset=2")
        pool.reset()
        _, _, _, infos = pool.step([ActionCmd()])
        self.assertEqual([f.rule_id for f in infos[0]["findings"]], ["L1_ENGINE_WORKER_CRASH"])
        self.assertEqual(infos[0]["findings"][0].details["exit_code"], 134)
        _, _, _, infos = pool.step([ActionCmd()])
        self.assertEqual(infos[0]["findings"], [])

    def test_worker_that_cannot_restart_is_disabled_and_training_continues(self) -> None:
        pool = self._pool(2, "--dies-for-good=w1")
        with self.assertLogs("goldsrc_gym.envs.worker_pool", level="WARNING"):
            summary = CampaignRLTrainer(pool, TrainerConfig(iterations=2, steps_per_iter=6)).train()
        self.assertEqual(summary.iterations_completed, 2)
        self.assertEqual([b.rule_id for b in summary.bugs_discovered], ["L1_ENGINE_WORKER_CRASH"])
        self.assertEqual(pool.disabled_workers, [1])
        _, _, _, infos = pool.step([ActionCmd()] * 2)
        self.assertNotIn("worker_disabled", infos[0])
        self.assertTrue(infos[1]["worker_disabled"])

    def test_training_stops_with_the_reason_when_no_worker_is_left(self) -> None:
        pool = self._pool(1, "--dies-for-good=w0")
        pool.reset()
        with self.assertLogs("goldsrc_gym.envs.worker_pool", level="WARNING"):
            with self.assertRaisesRegex(RuntimeError, "cannot start again"):
                pool.step([ActionCmd()])

    def test_program_that_exits_at_once_is_explained(self) -> None:
        pool = EngineWorkerPool(1, EngineWorkerConfig(custom_command=[sys.executable, "-c", "print('one frame')"]))
        self.addCleanup(pool.close)
        with self.assertRaisesRegex(RuntimeError, "QA worker build(.|\\n)*one frame"):
            pool.reset()

    def test_launch_options_match_the_engine(self) -> None:
        install = self.dir / "Half-Life"
        (install / "valve").mkdir(parents=True)
        (install / "cstrike").mkdir()
        self.assertEqual(split_game_dir(install), (install.resolve(), "valve"))
        self.assertEqual(split_game_dir(install / "valve"), (install.resolve(), "valve"))
        self.assertEqual(split_game_dir(install / "cstrike"), (install.resolve(), "cstrike"))

        worker = EngineWorkerHandle(0, EngineWorkerConfig(engine_binary=self.dir / "w", game_dir=install / "cstrike"))
        self.addCleanup(worker.stop)
        argv = worker._build_argv()
        self.assertNotIn("--headless", argv)  # makes the engine run one frame and exit
        self.assertIn(f"--base={install.resolve()}", argv)
        self.assertIn("--game=cstrike", argv)

    def test_steps_of_disabled_workers_do_not_change_the_policy(self) -> None:
        def update(junk: float) -> np.ndarray:
            buf = RecurrentRolloutBuffer(horizon=4, num_envs=2, obs_dim=76, hidden_dim=64, act_dim=1)
            rng = np.random.default_rng(0)
            for _ in range(4):
                obs, rewards = rng.normal(size=(2, 76)), rng.normal(size=2)
                obs[1], rewards[1] = junk, junk
                buf.add(
                    obs=obs, hidden=np.zeros((2, 64)), actions=np.ones((2, 1)), log_probs=np.full(2, -2.0),
                    rewards=rewards, dones=np.zeros(2), values=np.zeros(2), valid=np.array([True, False]),
                )
            buf.compute_gae(np.zeros(2))
            policy = RecurrentNumpyPpoPolicy()
            policy.ppo_update(buf)
            return policy.w_pi

        np.testing.assert_array_equal(update(0.0), update(50.0))


if __name__ == "__main__":
    unittest.main()
