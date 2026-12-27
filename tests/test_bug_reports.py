"""Stage 1 of the debug bots: only proven, short and unique bugs reach the inbox."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import textwrap
import unittest
import unittest.mock

import numpy as np

from goldsrc_gym import ActionCmd, BugFinding, EngineWorkerConfig, EngineWorkerPool
from goldsrc_gym.agents.bug_hunt import hunt, single_player_maps
from goldsrc_gym.agents.players import mixed_player
from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.bug_lab import BugLab, actions_that_matter
from goldsrc_gym.envs.bug_store import BugReport, BugStore
from goldsrc_gym.panel import BugInbox

# A flat world with faults. One forward action moves 32 units.
#   x >= 320   stuck for good          y >= 320   stuck for 5 decisions
#   x <= -320  engine crash            y <= -320  stuck, but only in the engine's first episode
#   standing still for 12 decisions on the map "slowmap": stuck for good
FAULTY_WORLD = textwrap.dedent(
    """\
    import math, sys, time
    from goldsrc_gym.protocol import NamedSharedMemorySlot
    from goldsrc_gym.types import SlotFlags

    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if "=" in a)
    shm = NamedSharedMemorySlot(opts["qa-shm"], create=False)
    s = shm.buffer.slot
    s.map_stem = opts["map"].encode()
    s.hud_scope_quads_drawn = 1
    s.slot_flags = int(SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY)
    x = y = yaw = 0.0
    solid = brief = steps = episode = 0
    end = time.perf_counter() + 90.0
    while time.perf_counter() < end:
        if s.req_seq == s.ack_seq:
            time.sleep(0.0002)
            continue
        if s.reset_requested:
            x = y = yaw = 0.0
            solid = brief = steps = 0
            episode += 1
        else:
            steps += 1
            yaw += math.radians(s.delta_yaw_deg)
            forever = x >= 320 or (y <= -320 and episode == 1) or (opts["map"] == "slowmap" and steps >= 12)
            if forever:
                solid += s.step_ticks
            elif y >= 320 and brief < 5:
                brief += 1
                solid += s.step_ticks
            else:
                solid = 0
                x += 32 * (s.forward_move * math.cos(yaw) + s.side_move * math.sin(yaw))
                y += 32 * (s.forward_move * math.sin(yaw) - s.side_move * math.cos(yaw))
            if x <= -320:
                sys.exit(139)
        s.origin_g[0], s.origin_g[1], s.all_solid_ticks = x, y, solid
        s.view_angles_deg[0] = math.degrees(yaw)
        s.total_sim_ticks = steps * 8
        s.health = 100
        s.ack_seq = s.req_seq
    """
)
STUCK, CRASH = "L1_HULL_ALL_SOLID", "L1_ENGINE_WORKER_CRASH"


def action(forward: float = 0.0, side: float = 0.0, yaw: float = 0.0) -> ActionCmd:
    return ActionCmd(forward_move=forward, side_move=side, delta_yaw_deg=yaw, step_ticks=8)


def report(**changes: object) -> BugReport:
    facts: dict[str, object] = dict(
        rule=STUCK, map="c1a0c", at=(1257.0, 614.0, -380.0), start_map="c1a0c", trace=[action(1.0)] * 3,
        severity="The player cannot continue", escape="0 of 8 players got free.", replays="3 of 3",
        needed_actions=3, original_actions=50, engine_build="abc", summary="wedged",
    )
    return BugReport(**{**facts, **changes})  # type: ignore[arg-type]


class WithFaultyEngine(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        (self.dir / "engine.py").write_text(FAULTY_WORLD, encoding="utf-8")

    def _config(self, map_stem: str = "testmap") -> EngineWorkerConfig:
        script = self.dir / "engine.py"
        return EngineWorkerConfig(custom_command=[sys.executable, str(script)], engine_binary=script, initial_map=map_stem)

    def _examine(self, trace: list[ActionCmd], rule: str, at: tuple[float, float], map_stem: str = "testmap") -> BugReport | str:
        pool = EngineWorkerPool(4, self._config(map_stem))
        self.addCleanup(pool.close)
        finding = BugFinding(rule, 1, "high", "test", map_stem, 0, 0, (*at, 0.0), (0.0, 0.0), 0)
        return BugLab(pool, shorten_s=20.0).examine(finding, trace, map_stem)


class TestBugLab(WithFaultyEngine):
    def test_real_bug_is_proven_and_shortened(self) -> None:
        detour = [action(side=1.0), action(yaw=30.0), action(yaw=-30.0), action(side=-1.0), action()]
        result = self._examine([*detour, *[action(1.0)] * 10, action(), action()], STUCK, (320.0, 0.0))
        assert isinstance(result, BugReport)
        self.assertEqual(result.replays, "3 of 3")
        self.assertEqual(result.severity, "The player cannot continue")
        self.assertIn("0 of 4 players", result.escape)
        self.assertEqual(result.needed_actions, 10, "exactly the ten steps to the faulty place matter")
        self.assertLessEqual(len(result.trace), 11)

    def test_stuck_place_that_everyone_can_leave_is_thrown_away(self) -> None:
        result = self._examine([action(yaw=45.0), action(yaw=45.0), *[action(1.0)] * 11], STUCK, (0.0, 320.0))
        self.assertIsInstance(result, str)
        self.assertIn("every player who tried got free", str(result))

    def test_alarm_that_does_not_come_back_is_thrown_away(self) -> None:
        trace = [action(yaw=-45.0), action(yaw=-45.0), *[action(1.0)] * 11]
        pool = EngineWorkerPool(4, self._config())
        self.addCleanup(pool.close)
        lab = BugLab(pool)
        self.assertTrue(all(lab.replay([trace] * 4, STUCK)), "the alarm is real in the engine's first episode")
        finding = BugFinding(STUCK, 1, "high", "test", "testmap", 0, 0, (0.0, -320.0, 0.0), (0.0, 0.0), 0)
        self.assertIn("only 0 of 3", str(lab.examine(finding, trace, "testmap")))

    def test_same_alarm_at_another_place_does_not_count(self) -> None:
        result = self._examine([action(1.0)] * 12, STUCK, (0.0, 900.0))
        self.assertIn("only 0 of 3", str(result))

    def test_earlier_harmless_alarm_does_not_hide_the_real_bug(self) -> None:
        brief = [*[action(yaw=45.0)] * 2, *[action(1.0)] * 10, *[action()] * 7]  # stuck for a moment at (0, 320)
        result = self._examine([*brief, *[action(yaw=-45.0)] * 2, *[action(1.0)] * 11, action()], STUCK, (320.0, 320.0))
        assert isinstance(result, BugReport), result
        self.assertGreaterEqual(result.at[0], 256.0)
        self.assertEqual(result.severity, "The player cannot continue")

    def test_crash_is_proven_and_shortened(self) -> None:
        result = self._examine([action(side=1.0), action(side=-1.0), *[action(-1.0)] * 10], CRASH, (-288.0, 0.0))
        assert isinstance(result, BugReport)
        self.assertEqual((len(result.trace), result.needed_actions), (10, 10))
        self.assertNotIn("end ", result.replay_file())

    def test_bug_that_only_needs_time_says_so(self) -> None:
        result = self._examine([action(yaw=8.0)] * 13, STUCK, (0.0, 0.0), "slowmap")
        assert isinstance(result, BugReport)
        self.assertEqual(result.needed_actions, 0)
        self.assertIn("without doing anything", result.how)
        self.assertEqual(actions_that_matter([action(), action(1.0)]), 1)


class TestHunt(WithFaultyEngine):
    def test_hunt_fills_the_inbox_once_per_bug(self) -> None:
        store = BugStore(self.dir / "bugs")
        said: list[str] = []
        atlas = Atlas(self.dir / "maps")
        told: list[str] = []
        first = hunt(
            self._config(), ["slowmap"], store, seconds=0.1, workers=4, episode_steps=20, atlas=atlas, say=said.append,
            on_new_bug=lambda found: told.append(found.id),
        )
        self.assertEqual(told, first.new_bugs, "every new bug is announced at once")
        self.assertGreater(Atlas(self.dir / "maps").listing()[0]["places"], 1, "the hunt saves its maps without a panel")
        self.assertEqual(first.maps_played, 1)
        self.assertGreaterEqual(len(first.new_bugs), 1)
        known = len(store.all())
        second = hunt(self._config(), ["slowmap"], store, seconds=0.1, workers=4, episode_steps=20, say=said.append)
        self.assertGreaterEqual(second.known_again, 1)
        self.assertEqual(len(store.all()), known + len(second.new_bugs))
        self.assertTrue(any(line.startswith("[BUG]") for line in said))

    def test_known_bug_is_not_announced_as_new(self) -> None:
        """The first alarm can be far from the stored place, while the shortened recording leads right to it."""
        store = BugStore(self.dir / "bugs")
        known = store.add(report(map="slowmap", at=(5000.0, 0.0, 0.0), verdict="real"))
        told: list[str] = []
        proven = report(map="slowmap", at=(5010.0, 0.0, 0.0))
        with unittest.mock.patch("goldsrc_gym.agents.bug_hunt.BugLab.examine", return_value=proven):
            result = hunt(
                self._config(), ["slowmap"], store, seconds=0.1, workers=4, episode_steps=20, say=lambda _: None,
                on_new_bug=lambda found: told.append(found.id),
            )
        self.assertGreaterEqual(result.known_again, 1)
        self.assertEqual((told, result.new_bugs), ([], []), "a known bug sends no mail")
        (kept,) = store.all()
        self.assertEqual((kept.id, kept.verdict), (known.id, "real"))
        self.assertGreater(kept.seen, 1, "it is still counted")

    def test_crawling_map_does_not_eat_the_whole_night(self) -> None:
        with unittest.mock.patch("goldsrc_gym.agents.bug_hunt.ROUND_SECONDS", 0.3):
            result = hunt(
                self._config(), ["testmap"], BugStore(self.dir / "bugs"), seconds=60.0, rounds=2, workers=2,
                episode_steps=10**6, say=lambda _: None,
            )
        self.assertEqual(result.maps_played, 2)
        self.assertGreater(result.game_seconds, 0.0)

    def test_broken_map_does_not_end_the_hunt(self) -> None:
        config = EngineWorkerConfig(custom_command=[sys.executable, "-c", "raise SystemExit(3)"], engine_binary=self.dir / "engine.py")
        result = hunt(config, ["badmap"], BugStore(self.dir / "bugs"), seconds=1.0, workers=1, say=lambda _: None)
        self.assertIn("badmap", result.failed_maps)

    def test_finds_all_single_player_maps(self) -> None:
        maps = self.dir / "Half-Life" / "valve" / "maps"
        maps.mkdir(parents=True)
        for name in ("c1a0", "c5a1", "t0a0b", "crossfire", "c1a0.txt"):
            (maps / (name if "." in name else f"{name}.bsp")).touch()
        self.assertEqual(single_player_maps(self.dir / "Half-Life"), ["t0a0b", "c1a0", "c5a1"])

    def test_mixed_players_take_turns(self) -> None:
        players = [lambda _obs, k=k: np.full((5, 5), k) for k in range(2)]
        self.assertEqual(mixed_player(players)(None)[:, 0].tolist(), [0, 1, 0, 1, 0])  # type: ignore[arg-type]


class TestInbox(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = BugStore(pathlib.Path(tmp.name))

    def test_same_place_is_one_bug_and_keeps_the_shorter_recording(self) -> None:
        self.store.add(report())
        self.store.add(report(at=(1300.0, 600.0, -380.0), trace=[action(1.0)]))
        self.store.add(report(at=(9000.0, 0.0, 0.0)))
        self.store.add(report(rule=CRASH))
        bugs = {(b.rule, round(b.at[0])): b for b in self.store.all()}
        self.assertEqual(len(bugs), 3)
        self.assertEqual((bugs[STUCK, 1257].seen, len(bugs[STUCK, 1257].trace)), (2, 1))

    def test_known_bug_takes_the_recording_that_works_on_the_newer_engine(self) -> None:
        old = self.store.add(report(engine_build="old", trace=[action(1.0)], verdict="real"))
        longer = [action(1.0)] * 3
        self.store.add(report(engine_build="new", trace=longer, severity="The player is held up", replays="3 of 3"))
        kept = self.store.get(old.id)
        assert kept is not None
        self.assertEqual((kept.engine_build, len(kept.trace), kept.severity), ("new", 3, "The player is held up"))
        self.assertEqual((kept.verdict, kept.seen), ("real", 2), "a new sighting never changes what a person said")

    def test_verdicts_measure_trust_and_survive_new_sightings(self) -> None:
        a, b = self.store.add(report()), self.store.add(report(map="c1a1"))
        inbox = BugInbox(self.store)
        self.assertTrue(inbox.judge(a.id, "real"))
        self.assertTrue(inbox.judge(b.id, "false"))
        self.assertEqual(self.store.trust(), (1, 2))
        self.store.saw_again(a)  # `a` was read before the verdict
        self.assertEqual(self.store.trust(), (1, 2))
        self.assertTrue(inbox.judge(a.id, "open"))
        self.assertEqual(self.store.trust(), (0, 1))
        self.assertFalse(inbox.judge(a.id, "maybe"))
        self.assertFalse(inbox.judge("../../secrets", "real"))
        json.dumps(inbox.listing())
        self.assertEqual(inbox.listing()["bugs"][0]["level"], "blocker")
        self.assertEqual(report(severity="Some players cannot get free").level, "problem")

    def test_draft_and_recording_contain_what_is_needed_and_no_local_paths(self) -> None:
        bug = self.store.add(report())
        draft = (self.store.folder / f"{bug.id}.md").read_text(encoding="utf-8")
        for text in ("c1a0c.bsp", "setpos 1257 614 -380", "3 of 3"):
            self.assertIn(text, draft)
        self.assertNotIn(str(self.store.folder), draft)
        lines = (self.store.folder / f"{bug.id}.replay").read_text(encoding="ascii").splitlines()
        self.assertEqual(lines[:3], ["GSR_QA_REPLAY 1", "map c1a0c", "end 1257.0000 614.0000 -380.0000"])
        self.assertEqual(lines[3], "in 8 1 0 0 0 0 0 0")

    def test_watching_needs_the_game(self) -> None:
        bug = self.store.add(report())
        self.assertFalse(BugInbox(self.store).watch(bug.id))
        with tempfile.TemporaryDirectory() as tmp:
            game = pathlib.Path(tmp) / "Half-Life"
            (game / "valve").mkdir(parents=True)
            inbox = BugInbox(self.store, game_bin=pathlib.Path(sys.executable), game_dir=game)
            self.assertTrue(inbox.can_watch)
            self.assertFalse(inbox.watch("unknown_bug"))
            self.assertTrue(inbox.watch(bug.id))
            assert inbox._game is not None
            inbox._game.wait(10)


if __name__ == "__main__":
    unittest.main()
