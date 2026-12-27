"""The alarms for crates, breakable things, buttons and lifts: when they must ring, and when they must stay quiet."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import textwrap
import unittest

from goldsrc_gym import ActionCmd, BugFinding, EngineWorkerConfig, EngineWorkerPool
from goldsrc_gym.envs.bug_lab import BugLab
from goldsrc_gym.envs.bug_store import TITLES, BugReport
from goldsrc_gym.oracle.watchdogs import MAP_OBJECTS, BugWatchdogSuite
from goldsrc_gym.protocol.shm_layout import SharedMemorySlotBuffer

STUCK = "L1_CRATE_STUCK"
WAIT, PUSH = ActionCmd(step_ticks=8), ActionCmd(forward_move=1.0, step_ticks=8)

# A room with a crate that does not move. The engine counts it after five decisions of pushing.
CRATE_ROOM = textwrap.dedent(
    """\
    import sys, time
    from goldsrc_gym.protocol import NamedSharedMemorySlot
    from goldsrc_gym.types import LocomotionFlags, SlotFlags

    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if "=" in a)
    shm = NamedSharedMemorySlot(opts["qa-shm"], create=False)
    s = shm.buffer.slot
    s.map_stem = opts["map"].encode()
    s.hud_scope_quads_drawn = 1
    s.slot_flags = int(SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY)
    s.locomotion_flags = int(LocomotionFlags.ON_GROUND)
    s.health = 100
    pushed = 0
    end = time.perf_counter() + 60.0
    while time.perf_counter() < end:
        if s.req_seq == s.ack_seq:
            time.sleep(0.0002)
            continue
        pushed = 0 if s.reset_requested else pushed + int(s.forward_move > 0.5)
        s.stuck_crate_count = int(pushed >= 5)
        s.ack_seq = s.req_seq
    """
)


class TestAlarm(unittest.TestCase):
    def setUp(self) -> None:
        self.buffer = SharedMemorySlotBuffer()
        self.suite = BugWatchdogSuite(enable_layer2=False)

    def _rules(self, stem: str = "c1a2", **counters: int) -> list[str]:
        slot = self.buffer.slot
        slot.map_stem = stem.encode()
        for _, name, _ in MAP_OBJECTS:
            setattr(slot, name, counters.get(name, 0))
        found = self.suite.evaluate(self.buffer.read_observation(), self.buffer.read_oracle_telemetry(), PUSH, 0)
        return [f.rule_id for f in found]

    def test_quiet_without_a_problem(self) -> None:
        self.assertEqual([self._rules() for _ in range(5)], [[]] * 5)

    def test_every_counter_has_its_own_alarm_and_title(self) -> None:
        for rule, counter, _ in MAP_OBJECTS:
            self.suite.reset()
            self.assertEqual(self._rules(**{counter: 1}), [rule])
            self.assertIn(rule, TITLES)

    def test_each_crate_rings_once(self) -> None:
        self.assertEqual([self._rules(stuck_crate_count=n) for n in (1, 1, 2, 2)], [[STUCK], [], [STUCK], []])

    def test_a_new_map_starts_from_zero(self) -> None:
        self.assertEqual(self._rules(stuck_crate_count=2), [STUCK])
        self.assertEqual(self._rules("c1a3"), [])
        self.assertEqual(self._rules("c1a3", stuck_crate_count=1), [STUCK])
        self.assertEqual(self._rules("c1a4", stuck_crate_count=1), [STUCK], "also when the number stays the same")

    def test_a_new_episode_starts_from_zero(self) -> None:
        self.assertEqual(self._rules(stuck_crate_count=1), [STUCK])
        self.suite.reset()
        self.assertEqual(self._rules(stuck_crate_count=1), [STUCK])


class TestReports(unittest.TestCase):
    def _examine(self, trace: list[ActionCmd]) -> BugReport | str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = pathlib.Path(tmp.name) / "engine.py"
        script.write_text(CRATE_ROOM, encoding="utf-8")
        config = EngineWorkerConfig(custom_command=[sys.executable, str(script)], engine_binary=script, initial_map="c1a2")
        pool = EngineWorkerPool(4, config)
        self.addCleanup(pool.close)
        finding = BugFinding(STUCK, 1, "high", "test", "c1a2", 0, 0, (0.0, 0.0, 0.0), (0.0, 0.0), 0)
        return BugLab(pool, shorten_s=10.0).examine(finding, trace, "c1a2")

    def test_stuck_crate_is_proven_and_shortened(self) -> None:
        result = self._examine([*[WAIT] * 20, *[PUSH] * 8])
        assert isinstance(result, BugReport), result
        self.assertEqual((result.replays, result.needed_actions, len(result.trace)), ("3 of 3", 5, 5))
        self.assertEqual((result.title, result.level), ("Crate cannot be moved", "problem"))
        self.assertEqual(result.severity, "Something on the map does not work")

    def test_alarm_that_does_not_come_back_is_thrown_away(self) -> None:
        self.assertIn("only 0 of 3", str(self._examine([WAIT] * 5)))


if __name__ == "__main__":
    unittest.main()
