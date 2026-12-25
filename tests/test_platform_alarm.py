"""The alarm for players who slide on moving platforms: when it must ring, and when it must stay quiet."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import textwrap
import unittest

from goldsrc_gym import ActionCmd, BugFinding, EngineWorkerConfig, EngineWorkerPool
from goldsrc_gym.agents.bug_hunt import hunt
from goldsrc_gym.envs.bug_lab import BugLab
from goldsrc_gym.envs.bug_store import BugReport, BugStore
from goldsrc_gym.oracle.watchdogs import BugWatchdogSuite
from goldsrc_gym.protocol.shm_layout import SharedMemorySlotBuffer
from goldsrc_gym.types import ButtonMask, LocomotionFlags

SLIP, JUMP_KEY, JUMP = "L1_PLATFORM_SLIP", "L1_PLATFORM_SLIP_JUMP_KEY", "L1_PLATFORM_JUMP"
HOLD_JUMP = ActionCmd(button_mask=int(ButtonMask.JUMP), step_ticks=8)
WAIT = ActionCmd(step_ticks=8)

# A tram that drives 16 units per decision. The player slides as long as jump is held, and also in the first
# engine episode of the map "once". On the map "bumpy" the measurement shows normal noise.
TRAM_WORLD = textwrap.dedent(
    """\
    import sys, time
    from goldsrc_gym.protocol import NamedSharedMemorySlot
    from goldsrc_gym.types import ButtonMask, LocomotionFlags, SlotFlags

    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if "=" in a)
    shm = NamedSharedMemorySlot(opts["qa-shm"], create=False)
    s = shm.buffer.slot
    s.map_stem = opts["map"].encode()
    s.hud_scope_quads_drawn = 1
    s.slot_flags = int(SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY)
    s.locomotion_flags = int(LocomotionFlags.ON_GROUND | LocomotionFlags.ON_MOVING_PLATFORM)
    s.health = 100
    x = 0.0
    episode = 0
    end = time.perf_counter() + 60.0
    while time.perf_counter() < end:
        if s.req_seq == s.ack_seq:
            time.sleep(0.0002)
            continue
        if s.reset_requested:
            x, slide = 0.0, 0.0
            episode += 1
        else:
            pressed = bool(s.button_mask & int(ButtonMask.JUMP))
            slide = 200.0 if pressed or (opts["map"] == "once" and episode == 1) else 0.0
            if opts["map"] == "bumpy":
                slide = 17.0
            x += 16.0 + slide * 0.08
        s.platform_drift_speed_ups = slide
        s.origin_g[0] = x
        s.ack_seq = s.req_seq
    """
)


class TestAlarm(unittest.TestCase):
    def setUp(self) -> None:
        self.buffer = SharedMemorySlotBuffer()
        self.suite = BugWatchdogSuite(enable_layer2=False)

    def _rules(self, slide: float, cmd: ActionCmd = WAIT, *, lost: float = 0.0, ground: bool = True) -> list[str]:
        self.buffer.slot.map_stem = b"c0a0"
        self.buffer.slot.platform_drift_speed_ups = slide
        self.buffer.slot.platform_jump_loss_ups = lost
        self.buffer.slot.locomotion_flags = int(LocomotionFlags.ON_GROUND) if ground else 0
        found = self.suite.evaluate(self.buffer.read_observation(), self.buffer.read_oracle_telemetry(), cmd, 0)
        return [f.rule_id for f in found]

    def test_stays_quiet_for_normal_noise(self) -> None:
        for cmd in (WAIT, HOLD_JUMP, ActionCmd(forward_move=1.0)):
            self.assertEqual(self._rules(0.0, cmd), [])
            self.assertEqual(self._rules(17.0, cmd), [], "the most a healthy engine ever showed")
            self.assertEqual(self._rules(0.0, cmd, lost=17.0), [])

    def test_slide_is_noticed_also_while_walking(self) -> None:
        self.assertEqual(self._rules(120.0, ActionCmd(forward_move=1.0, step_ticks=8)), [SLIP])
        self.assertEqual(self._rules(120.0), [], "one slide is one alarm")
        self.assertEqual([self._rules(0.0), self._rules(120.0)], [[], [SLIP]], "the next slide may have another cause")

    def test_jump_key_gets_its_own_alarm(self) -> None:
        self.assertEqual(self._rules(120.0, HOLD_JUMP), [JUMP_KEY])
        self.assertEqual([self._rules(0.0), self._rules(120.0, HOLD_JUMP)], [[], []], "one per map is enough")
        self.assertEqual([self._rules(120.0) for _ in range(4)], [[]] * 4, "the measurement still contains the held key")
        self.assertEqual(self._rules(120.0), [SLIP], "and does not hide a slide without it")

    def test_lost_speed_in_a_jump_gets_its_own_alarm(self) -> None:
        self.assertEqual(self._rules(0.0, HOLD_JUMP, lost=200.0, ground=False), [JUMP])

    def test_slide_that_ends_in_the_air_is_still_a_slide(self) -> None:
        self.assertEqual(self._rules(149.0, HOLD_JUMP, ground=False), [JUMP_KEY], "seen on the real c0a0c")


class TestReports(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        (self.dir / "engine.py").write_text(TRAM_WORLD, encoding="utf-8")

    def _config(self, map_stem: str) -> EngineWorkerConfig:
        script = self.dir / "engine.py"
        return EngineWorkerConfig(custom_command=[sys.executable, str(script)], engine_binary=script, initial_map=map_stem)

    def _examine(self, trace: list[ActionCmd], rule: str, map_stem: str = "tram") -> BugReport | str:
        pool = EngineWorkerPool(4, self._config(map_stem))
        self.addCleanup(pool.close)
        finding = BugFinding(rule, 1, "high", "test", map_stem, 0, 0, (0.0, 0.0, 0.0), (0.0, 0.0), 0)
        return BugLab(pool, shorten_s=10.0).examine(finding, trace, map_stem)

    def test_slide_is_proven_and_shortened(self) -> None:
        result = self._examine([*[WAIT] * 20, HOLD_JUMP, WAIT, WAIT], JUMP_KEY)
        assert isinstance(result, BugReport), result
        self.assertEqual((result.replays, result.needed_actions, len(result.trace)), ("3 of 3", 1, 1))
        self.assertEqual(result.level, "problem")
        self.assertIn("while the jump key is held", result.title)

    def test_slide_that_does_not_come_back_is_thrown_away(self) -> None:
        self.assertIn("only 0 of 3", str(self._examine([WAIT] * 5, SLIP, "once")))

    def test_one_cause_is_one_report_per_map(self) -> None:
        store = BugStore(self.dir / "bugs")
        for seed in (0, 1):
            hunt(
                self._config("tram"), ["tram"], store, seconds=60.0, rounds=1, workers=4, episode_steps=60, seed=seed,
                say=lambda _: None,
            )
        self.assertEqual([r.rule for r in store.all()], [JUMP_KEY], "wherever the tram was at that moment")
        self.assertGreater(store.all()[0].seen, 1)

    def test_other_kinds_of_bugs_still_need_the_same_place(self) -> None:
        def report(rule: str) -> BugReport:
            return BugReport(rule, "c0a0", (0.0, 0.0, 0.0), "c0a0", [WAIT], "s", "e", "3 of 3", 0, 1, "x", "s")

        self.assertFalse(report("L1_HULL_ALL_SOLID").same_bug("L1_HULL_ALL_SOLID", "c0a0", (900.0, 0.0, 0.0)))
        self.assertTrue(report(JUMP_KEY).same_bug(JUMP_KEY, "c0a0", (9000.0, 0.0, 0.0)))
        self.assertTrue(report(SLIP).same_bug(SLIP, "c0a0", (300.0, 0.0, 0.0)))
        self.assertFalse(report(SLIP).same_bug(SLIP, "c0a0", (900.0, 0.0, 0.0)), "another place on the route")
        self.assertFalse(report(SLIP).same_bug(JUMP_KEY, "c0a0", (0.0, 0.0, 0.0)))
        self.assertFalse(report(SLIP).same_bug(SLIP, "c0a0d", (0.0, 0.0, 0.0)))

    def test_healthy_ride_reports_nothing(self) -> None:
        store = BugStore(self.dir / "bugs")
        result = hunt(
            self._config("bumpy"), ["bumpy"], store, seconds=60.0, rounds=1, workers=4, episode_steps=60, say=lambda _: None
        )
        self.assertEqual((result.alarms, store.all()), (0, []))


if __name__ == "__main__":
    unittest.main()
