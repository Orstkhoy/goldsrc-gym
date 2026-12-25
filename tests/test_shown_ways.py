"""Lessons from a person: from the recording to the way the bot follows. No game is started, and no game file is needed."""

from __future__ import annotations

import pathlib
import tempfile
import time
import unittest

import numpy as np

from goldsrc_gym.agents.inner_life import DECISION_S, InnerLife
from goldsrc_gym.envs import classroom
from goldsrc_gym.envs.classroom import Classroom, Homework
from goldsrc_gym.envs.demo_file import MOMENT, DemoPart
from goldsrc_gym.envs.ways import DUCK, FRIEND, JUMP, SOMEBODY, STUCK_S, USE, Follower, Way, WayBook, ways_of
from goldsrc_gym.types import ButtonMask
from test_aerzu import look
from test_compare_original import recording


def walk(ticks: int = 300, *, use_at: int = -1, step: float = 4.0, stem: str = "c1a0") -> DemoPart:
    m = np.zeros(ticks, dtype=MOMENT)
    m["origin"][:, 0] = np.arange(ticks) * step
    m["eye"], m["health"], m["ms"] = 28.0, 100, 10
    if use_at >= 0:
        m["buttons"][use_at : use_at + 5] = int(ButtonMask.USE)
        m["yaw"][use_at] = 90.0
    return DemoPart("x", stem, m)


def everything(points: np.ndarray) -> np.ndarray:
    return np.ones(len(points), dtype=bool)


class Folder(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.book = WayBook(self.dir / "ways")


class TestWays(Folder):
    def test_waiting_and_loaded_games_are_no_part_of_a_way(self) -> None:
        part = walk(400, use_at=100)
        part.moments["origin"][200:, 0] += 5000.0  # a loaded game
        part.moments["origin"][250:300] = part.moments["origin"][250]  # waits for half a second
        part.moments["origin"][300:, 0] -= 196.0
        part.moments["buttons"][60:64] = int(ButtonMask.JUMP)
        part.moments["eye"][80:84] = 12.0
        ways = [w for _, w in ways_of([part], FRIEND)]
        self.assertEqual(len(ways), 2)
        self.assertLess(max(np.linalg.norm(np.diff(w.points[:, :3], axis=0), axis=1).max() for w in ways), 260.0)
        keys = int(np.bitwise_or.reduce(ways[0].points[:, 5].astype(int)))
        self.assertEqual(keys, JUMP | DUCK | USE)
        self.assertEqual(int(((ways[0].points[:, 5].astype(int) & USE) > 0).sum()), 1, "one press, however long it was held")

    def test_the_book_keeps_ways_and_puts_the_friend_first(self) -> None:
        self.assertEqual(self.book.add(ways_of([walk()], FRIEND)), ["c1a0"])
        self.book.add(ways_of([walk(step=5.0)], SOMEBODY))
        self.assertEqual([w.who for w in WayBook(self.dir / "ways").on("c1a0")], [FRIEND, SOMEBODY])
        (self.dir / "ways" / "c1a1.json").write_text('{"ways": [{"who": "friend", "points": [1, 2]}, 5, {"who": "x"}]}', encoding="utf-8")
        self.assertEqual((self.book.on("c1a1"), self.book.on("../c1a0"), self.book.on("c5a1")), ([], [], []))


class TestFollowing(Folder):
    def follow(self, use_at: int = -1) -> Follower:
        self.book.add(ways_of([walk(use_at=use_at)], FRIEND))
        return Follower(self.book)

    def test_it_leads_along_the_way_to_its_end(self) -> None:
        f, x, seen = self.follow(), 0.0, []
        for k in range(200):
            step = f.step("c1a0", np.array([x, 10.0, 0.0]), k * DECISION_S, everything, pressed_use=False)
            if step is None:
                break
            seen.append(step.at[0] - x)
            x += 20.0
        self.assertEqual(f.ended, "the end")
        self.assertGreater(x, 1000.0)
        self.assertGreater(min(seen[:-5]), 0.0, "always forwards")

    def test_it_does_not_run_past_a_button(self) -> None:
        f = self.follow(use_at=100)  # at x = 400, looking to the left
        for k in range(30):
            step = f.step("c1a0", np.array([min(20.0 * k, 400.0), 0.0, 0.0]), k * DECISION_S, everything, pressed_use=False)
            assert step is not None
        self.assertTrue(step.keys & USE)
        self.assertGreater(step.at[1], 50.0, "it looks where the person looked")
        after = f.step("c1a0", np.array([400.0, 0.0, 0.0]), 3.0, everything, pressed_use=True)
        assert after is not None
        self.assertFalse(after.keys & USE)
        self.assertGreater(after.at[0], 430.0)

    def test_it_gives_up_when_nothing_moves_and_when_he_is_far_away(self) -> None:
        f = self.follow()
        here = np.array([0.0, 0.0, 0.0])
        steps = [f.step("c1a0", here, k * DECISION_S, everything, pressed_use=False) for k in range(int(STUCK_S / DECISION_S) + 3)]
        self.assertIsNotNone(steps[0])
        self.assertIsNone(steps[-1])
        self.assertEqual(f.ended, "stuck")
        self.assertIsNone(Follower(self.book).step("c1a0", np.array([0.0, 5000.0, 0.0]), 0.0, everything, pressed_use=False))
        self.assertIsNone(Follower(self.book).step("c1a1", here, 0.0, everything, pressed_use=False))

    def test_he_can_want_it_and_tells_when_he_is_stuck(self) -> None:
        self.book.add(ways_of([walk()], FRIEND))
        life = InnerLife(lambda _stem: [], book=self.book)
        life.wake_up("c1a0")
        life.notice(look(), "c1a0", {}, pressed_use=False)
        self.assertTrue(life.want("friends_way"))
        self.assertIn("My friend went here.", life.situation(look())[0])
        for _ in range(int(STUCK_S / DECISION_S) + 5):
            life.notice(look(), "c1a0", {}, pressed_use=False)
        self.assertIsNone(life.wish)
        self.assertTrue(any("stuck on my friend's way" in e for e in life.senses.events))


class TestClassroom(Folder):
    def setUp(self) -> None:
        super().setUp()
        self.valve = self.dir / "Half-Life" / "valve"
        self.valve.mkdir(parents=True)
        (self.dir / "steam.exe").write_bytes(b"")
        (self.valve / "old.dem").write_bytes(recording(["c1a0"]))
        self.commands: list[list[str]] = []
        self.playing = False
        self.home = self.dir / "aerzu"
        self.home.mkdir()
        self.room = Classroom(
            self.home, self.dir / "Half-Life", "valve", ["c1a0", "c1a1"], start=self.commands.append, playing=lambda: self.playing
        )
        self.quiet, classroom.QUIET_S = classroom.QUIET_S, 0.0
        self.addCleanup(lambda: setattr(classroom, "QUIET_S", self.quiet))

    def test_from_the_button_to_what_he_knows(self) -> None:
        homework = Homework(self.home)
        self.assertTrue(self.room.begin())
        self.assertFalse(self.room.begin(), "one lesson at a time")
        (command,) = self.commands
        self.assertEqual(command[1:5], ["-applaunch", "70", "+map", self.room.state()["map"]])
        name = command[-1] + ".dem"
        self.playing = True
        self.room.look()
        self.assertEqual(self.room.state()["status"], "opening")
        whole = recording(["c1a0", "c1a1"])
        running = whole[:540] + bytes(4) + whole[544:]  # the list of parts comes last
        (self.valve / name).write_bytes(running)
        self.room.look()
        self.room.look()
        self.assertEqual(self.room.state()["status"], "recording")
        self.assertEqual(homework.new(), [])
        self.playing = False  # the game was closed hard
        self.room.look()
        state = self.room.state()
        self.assertEqual((state["status"], state["maps"]), ("learned", ["c1a0", "c1a1"]))
        self.assertEqual((homework.new(), homework.new()), (["c1a0", "c1a1"], []))
        self.assertTrue(all(w.who == FRIEND for w in self.room.book.on("c1a0")))
        self.assertEqual(self.room.book.on("c1a0")[0].who, FRIEND)

    def test_old_recordings_are_left_alone_and_new_ones_need_no_button(self) -> None:
        self.room.look()
        self.assertEqual(self.room.state()["status"], "none")
        (self.valve / "mine.dem").write_bytes(recording(["c1a1"]))
        self.room.look()
        self.room.look()
        self.assertEqual(self.room.state()["maps"], ["c1a1"])
        self.assertEqual(self.room.next_map()[0], "c1a0", "a map that he does not know yet comes first")

    def test_a_game_that_does_not_record_is_told(self) -> None:
        self.room.begin()
        self.playing = True
        self.room._lesson["since"] = time.time() - 200.0
        self.room.look()
        state = self.room.state()
        self.assertEqual(state["status"], "failed")
        self.assertIn("type: record aerzu_", state["words"])
        self.assertFalse(self.room.begin(), "the game is still open")

    def test_only_known_maps_can_be_started(self) -> None:
        (self.home / "needs.json").write_text('{"needs": [{"map": "c9 +quit"}, 7, {"map": "c1a1", "why": "ladders"}]}', encoding="utf-8")
        self.assertEqual(self.room.next_map(), ("c1a1", "ladders"))


if __name__ == "__main__":
    unittest.main()
