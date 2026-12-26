"""Lessons from a person: from the recording to the way the bot follows. No game is started, and no game file is needed."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from goldsrc_gym.agents.inner_life import DECISION_S, InnerLife
from goldsrc_gym.envs import classroom
from goldsrc_gym.envs.classroom import Classroom, Homework
from goldsrc_gym.envs.demo_file import MOMENT, DemoPart
from goldsrc_gym.envs.play_file import read_play
from goldsrc_gym.envs.ways import AVOID, CLIMB, DUCK, FRIEND, HIT, JUMP, SOMEBODY, STUCK_S, USE, Follower, Step, Way, WayBook, ways_of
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
        part.moments["ground"] = 1
        part.moments["ground"][62:70] = 0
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

    def test_he_jumps_exactly_where_the_person_took_off(self) -> None:
        part = walk()
        part.moments["ground"] = 1
        part.moments["buttons"][95:125] = int(ButtonMask.JUMP)  # pressed a bit before, and held in the air
        part.moments["ground"][103:140] = 0  # the last moment on the ground is at x = 408
        self.book.add(ways_of([part], FRIEND))
        f, jumps = Follower(self.book), []
        for k in range(30):
            step = f.step("c1a0", np.array([26.0 * k, 0.0, 0.0]), k * DECISION_S, everything, pressed_use=False)
            assert step is not None
            if step.keys & JUMP:
                jumps.append(26.0 * k)
        self.assertEqual(jumps[0], 416.0, "390 would be too early for a gap")
        self.assertLessEqual(max(jumps), 450.0)

    def test_in_the_air_he_pulls_up_his_feet_instead_of_jumping(self) -> None:
        part = walk()
        part.moments["ground"] = 1
        part.moments["buttons"][95:125] = int(ButtonMask.JUMP)
        part.moments["ground"][103:140] = 0
        part.moments["eye"][106:140] = 12.0
        self.book.add(ways_of([part], FRIEND))
        f, at = Follower(self.book), np.array([412.0, 0.0, 0.0])
        f.step("c1a0", at - (40.0, 0.0, 0.0), 0.0, everything, pressed_use=False)
        ground = f.step("c1a0", at, 0.1, everything, pressed_use=False)
        air = f.step("c1a0", at + (0.0, 0.0, 30.0), 0.2, everything, pressed_use=False, in_air=True)
        assert ground is not None and air is not None
        self.assertEqual((ground.keys & (JUMP | DUCK), air.keys & (JUMP | DUCK)), (JUMP, DUCK))

    def test_he_hops_when_something_is_in_the_way(self) -> None:
        f = self.follow()
        steps = [f.step("c1a0", np.array([200.0, 0.0, 0.0]), k * 1.0, everything, pressed_use=False) for k in range(5)]
        self.assertEqual([bool(s and s.keys & JUMP) for s in steps], [False, False, False, True, True])

    def test_the_last_step_of_a_long_leap_ends_the_way(self) -> None:
        f = self.follow()
        for k, x in enumerate((0.0, 1100.0, 1196.0)):
            f.step("c1a0", np.array([x, 0.0, 0.0]), float(k), everything, pressed_use=False)
            f.index = max(f.index, len(self.book.on("c1a0")[0].points) - 4) if k == 1 else f.index
        self.assertEqual(f.ended, "the end")

    def test_he_hits_what_the_person_hit(self) -> None:
        part = walk()
        part.moments["buttons"][100:130] = int(ButtonMask.ATTACK1)  # from x = 400 on
        part.moments["pitch"][100] = 20.0
        self.book.add(ways_of([part], FRIEND))
        f = Follower(self.book)
        before = f.step("c1a0", np.array([200.0, 0.0, 0.0]), 0.0, everything, pressed_use=False)
        there = f.step("c1a0", np.array([384.0, 0.0, 0.0]), 1.0, everything, pressed_use=False)
        after = f.step("c1a0", np.array([700.0, 0.0, 0.0]), 2.0, everything, pressed_use=False)
        assert before is not None and there is not None and after is not None
        self.assertEqual((bool(before.keys & HIT), bool(there.keys & HIT), bool(after.keys & HIT)), (False, True, False))
        self.assertGreater(there.at[0], 450.0)
        self.assertLess(there.at[2], 10.0, "it looks down like the person")

    def test_he_picks_up_what_the_person_picked_up(self) -> None:
        f = self.follow()
        crowbar = [(400.0, 24.0, -30.0), (400.0, 300.0, 0.0)]  # and one that the person did not walk over

        def at(x: float, y: float, clock: float) -> Step:
            step = f.step("c1a0", np.array([x, y, 0.0]), clock, everything, pressed_use=False, items=crowbar)
            assert step is not None
            return step

        at(300.0, -40.0, 0.0)
        for k in range(3):  # he cuts the corner
            step = at(420.0 + 20.0 * k, -40.0, 1.0 + k)
            self.assertEqual(step.at[:2], (400.0, 24.0), "back to the crowbar")
        self.assertGreater(at(405.0, 10.0, 4.5).at[0], 430.0, "he has it, so he goes on")
        # If it cannot be reached, he goes on after a while
        f.forget()
        at(400.0, -60.0, 10.0)
        self.assertGreater(at(400.0, -60.0, 10.5 + STUCK_S).at[1], 0.0)
        self.assertGreater(at(440.0, -60.0, 11.0 + STUCK_S).at[0], 460.0)

    def test_a_fall_teaches_the_way_out_but_he_does_not_jump_in(self) -> None:
        def go(*corners: tuple[float, float, float]) -> np.ndarray:
            legs = [np.linspace(a, b, max(2, int(np.linalg.norm(np.subtract(b, a)) / 4))) for a, b in zip(corners, corners[1:])]
            return np.concatenate(legs)

        # To the gap, down into it, along its floor, up again to where they fell, and over it with a jump
        way = go((0, 0, 200), (400, 0, 200), (440, 0, 40), (440, 300, 40), (400, 300, 200), (400, 0, 200), (900, 0, 200))
        m = np.zeros(len(way), dtype=MOMENT)
        m["origin"], m["eye"], m["ms"] = way, 28.0, 10
        self.book.add(ways_of([DemoPart("x", "c1a0", m)], FRIEND))
        main, out = self.book.on("c1a0")
        self.assertGreater(main.points[:, 2].min(), 190.0)
        self.assertLess(out.points[:, 2].min(), 50.0)
        f = Follower(self.book)
        f.step("c1a0", np.array([380.0, 0.0, 200.0]), 0.0, everything, pressed_use=False)
        self.assertIs(f.way, main)
        for k in range(12):  # he falls in, somewhere else than the person
            f.step("c1a0", np.array([470.0, 60.0, 40.0]), 0.5 + 0.1 * k, everything, pressed_use=False)
        self.assertIs(f.way, out)
        step = f.step("c1a0", np.array([440.0, 280.0, 40.0]), 3.0, everything, pressed_use=False)
        assert step is not None
        self.assertGreater(step.at[2], 70.0, "and up again")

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

    def test_on_a_ladder_it_faces_the_way_the_person_faced(self) -> None:
        m = np.zeros(300, dtype=MOMENT)
        m["origin"][:100, 0] = np.linspace(0.0, 200.0, 100)
        m["origin"][100:200] = np.stack([np.full(100, 200.0), np.zeros(100), np.linspace(0.0, 256.0, 100)], axis=1)
        m["origin"][200:] = np.stack([np.linspace(200.0, 400.0, 100), np.zeros(100), np.full(100, 256.0)], axis=1)
        m["eye"], m["pitch"], m["ms"] = 28.0, -40.0, 10
        self.book.add(ways_of([DemoPart("x", "c1a0", m)], FRIEND))
        ladder = [((216.0, -16.0, -36.0), (220.0, 16.0, 240.0))]
        f = Follower(self.book)

        def at(x: float, y: float, z: float, clock: float, ladders: list = ladder) -> Step:  # type: ignore[type-arg]
            step = f.step("c1a0", np.array([x, y, z]), clock, everything, pressed_use=False, ladders=ladders)
            assert step is not None
            return step

        below = at(120.0, 0.0, 0.0, 0.0)
        self.assertFalse(below.keys & CLIMB)
        self.assertLess(below.at[2], 80.0, "to the foot of the ladder first, not to the top")
        for k, z in enumerate((20.0, 90.0, 160.0)):
            step = at(200.0, 6.0, z, 1.0 + k)
            self.assertTrue(step.keys & CLIMB)
            self.assertGreater(step.at[0], 230.0, "into the ladder")
            self.assertGreater(step.at[2], z + 50.0, "and up")
        for k in range(4):
            step = at(200.0, 40.0, 0.0, 4.0 + 0.3 * k)  # he fell off
        self.assertLess(step.at[2], 80.0, "back to the foot of the ladder")
        self.assertTrue(at(200.0, 0.0, 0.0, 5.5).keys & CLIMB)
        at(200.0, 0.0, 80.0, 6.0)
        self.assertFalse(at(200.0, 0.0, 170.0, 6.5, []).keys & CLIMB, "a lift is no ladder")
        self.assertFalse(at(260.0, 0.0, 256.0, 7.0).keys & CLIMB)

    def test_it_gives_up_when_nothing_moves_and_when_he_is_far_away(self) -> None:
        f = self.follow()
        here = np.array([0.0, 0.0, 0.0])
        steps = [f.step("c1a0", here, k * DECISION_S, everything, pressed_use=False) for k in range(int(STUCK_S / DECISION_S) + 3)]
        self.assertIsNotNone(steps[0])
        self.assertIsNone(steps[-1])
        self.assertEqual(f.ended, "stuck")
        self.assertIsNone(Follower(self.book).step("c1a0", np.array([0.0, 5000.0, 0.0]), 0.0, everything, pressed_use=False))
        self.assertIsNone(Follower(self.book).step("c1a1", here, 0.0, everything, pressed_use=False))

    def test_after_getting_stuck_he_joins_the_way_somewhere_else(self) -> None:
        self.book.add(ways_of([walk()], FRIEND))
        f, here = Follower(self.book), np.array([330.0, 40.0, 0.0])
        f.step("c1a0", here, 0.0, everything, pressed_use=False)
        first, clock = f.index, 0.0
        while f.way is not None:
            clock += 0.5
            f.step("c1a0", here, clock, everything, pressed_use=False)
        goal = self.book.on("c1a0")[0].points[f.index, :3]
        f.step("c1a0", here, clock + 5.0, everything, pressed_use=False)
        assert f.way is not None
        self.assertGreaterEqual(float(np.linalg.norm(f.way.points[f.index, :3] - goal)), AVOID)
        f = Follower(self.book)
        f.step("c1a0", here, 0.0, everything, pressed_use=False)
        self.assertEqual(f.index, first, "somebody who was never stuck begins at the nearest point")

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


def played(maps: list[str], *, rows: int = 300, end: bool = True) -> str:
    """What GoldSrc Reborn writes while somebody walks straight ahead and presses use once."""
    out = ["GSR_PLAY 1"]
    for stem in maps:
        out.append(f"map {stem}")
        out += [
            f"at 10 {i * 4.0} 8 36 400 0 0 90 -5 {int(i > 200)} 1 0 100 1 0 0 {int(ButtonMask.USE) if i in (100, 101) else 0}" for i in range(rows)
        ]
    return "\n".join(out + ["end"] * end) + "\n"


class TestPlayFile(Folder):
    def read(self, text: str) -> list[DemoPart]:
        file = self.dir / "a.gsrplay"
        file.write_text(text, encoding="utf-8")
        return read_play(file)

    def test_it_reads_what_the_game_wrote(self) -> None:
        first, second = self.read(played(["T0a0a", "t0a0b"]))
        self.assertEqual((first.map, second.map, len(first.moments)), ("t0a0a", "t0a0b", 300))
        m = first.moments[250]
        self.assertEqual((list(m["origin"]), float(m["yaw"]), float(m["pitch"]), float(m["eye"])), ([1000.0, 8.0, 36.0], 90.0, -5.0, 12.0))
        ((_, way), _) = ways_of([first, second], FRIEND)
        self.assertEqual(int(((way.points[:, 5].astype(int) & USE) > 0).sum()), 1)

    def test_a_damaged_file_gives_what_is_whole(self) -> None:
        text = played(["t0a0a"], end=False)
        self.assertEqual(len(self.read(text[:-20])[0].moments), 299)
        bad = text + "map ../../x\nat 10 nan 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\nat 10 1e30 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\nat x\n"
        (part,) = self.read(bad)
        self.assertEqual((part.map, len(part.moments)), ("t0a0a", 300))
        with self.assertRaises(ValueError):
            self.read("HLDEMO")


class Game:
    """Stands in for the running game."""

    def __init__(self) -> None:
        self.open = True

    def poll(self) -> int | None:
        return None if self.open else 0


class TestClassroom(Folder):
    def setUp(self) -> None:
        super().setUp()
        self.valve = self.dir / "Half-Life" / "valve"
        self.valve.mkdir(parents=True)
        (self.valve / "old.dem").write_bytes(recording(["c1a0"]))
        self.commands: list[list[str]] = []
        self.game = Game()
        self.home = self.dir / "aerzu"
        self.home.mkdir()
        self.room = self.classroom()
        self.quiet, classroom.QUIET_S = classroom.QUIET_S, 0.0
        self.addCleanup(lambda: setattr(classroom, "QUIET_S", self.quiet))

    def classroom(self, **more: object) -> Classroom:
        def start(command: list[str]) -> Game:
            self.commands.append(command)
            return self.game

        options = {"game_bin": self.dir / "goldsrc_reborn.exe", "start": start, **more}
        return Classroom(self.home, self.dir / "Half-Life", "valve", ["c1a0", "c1a1"], **options)  # type: ignore[arg-type]

    def test_from_the_button_to_what_he_knows(self) -> None:
        homework = Homework(self.home)
        self.assertTrue(self.room.begin())
        self.assertFalse(self.room.begin(), "one lesson at a time")
        (command,) = self.commands
        given = dict(word[2:].split("=", 1) for word in command[1:])
        self.assertEqual(pathlib.Path(given["map"]), self.valve / "maps" / f"{self.room.state()['map']}.bsp")
        self.assertEqual((given["base"], given["game"]), (str(self.dir / "Half-Life"), "valve"))
        file = pathlib.Path(given["record"])
        file.write_text(played(["c1a0"], end=False), encoding="utf-8")
        self.room.look()
        self.assertEqual((self.room.state()["status"], homework.new()), ("recording", []))
        file.write_text(played(["c1a0", "c1a1"], end=False), encoding="utf-8")
        self.game.open = False  # closed hard, so the end is missing
        self.room.look()
        state = self.room.state()
        self.assertEqual((state["status"], state["maps"], state["seconds"]), ("learned", ["c1a0", "c1a1"], 6))
        self.assertEqual((homework.new(), homework.new()), (["c1a0", "c1a1"], []))
        self.assertEqual(self.room.book.on("c1a0")[0].who, FRIEND)
        self.assertEqual(self.room.next_map()[0], "c1a0", "both are known, so it starts again")
        self.assertEqual(state["again"], given["map"].split(".")[0].replace("\\", "/").rsplit("/", 1)[-1])
        self.game = Game()
        self.assertTrue(self.room.begin(again=True))
        self.assertIn(f"{state['again']}.bsp", self.commands[-1][3])

    def test_recordings_of_the_original_game_count_too_but_not_old_ones(self) -> None:
        self.room.look()
        self.assertEqual(self.room.state()["status"], "none")
        whole = recording(["c1a1"])
        (self.valve / "mine.dem").write_bytes(whole[:540] + bytes(4) + whole[544:])  # the list of parts comes last
        self.room.look()
        self.room.look()
        self.assertEqual(self.room.state()["status"], "none", "still running")
        (self.valve / "mine.dem").write_bytes(whole)
        self.room.look()
        self.room.look()
        self.assertEqual(self.room.state()["maps"], ["c1a1"])
        self.assertEqual(self.room.next_map()[0], "c1a0", "a map that he does not know yet comes first")

    def test_a_game_that_does_not_record_is_told(self) -> None:
        self.room.begin()
        self.game.open = False
        self.room.look()
        self.assertEqual(self.room.state()["status"], "failed")
        self.assertTrue(self.room.state()["can_teach"])
        self.assertTrue(self.room.begin(), "and the next try is allowed")

    def test_without_the_game_there_is_no_button(self) -> None:
        room = self.classroom(game_bin=None)
        self.assertFalse(room.state()["can_teach"])
        self.assertFalse(room.begin())

    def test_there_is_nothing_to_repeat_before_the_first_lesson(self) -> None:
        self.assertIsNone(self.room.state()["again"])
        self.assertFalse(self.room.begin(again=True))
        self.assertEqual(self.commands, [])

    def test_only_known_maps_can_be_started(self) -> None:
        (self.home / "needs.json").write_text('{"needs": [{"map": "c9 +quit"}, 7, {"map": "c1a1", "why": "ladders"}]}', encoding="utf-8")
        self.assertEqual(self.room.next_map(), ("c1a1", "ladders"))


if __name__ == "__main__":
    unittest.main()
