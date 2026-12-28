"""The comparison with the original game, tested with made-up recordings and a stand-in engine. Needs no game files."""

from __future__ import annotations

import pathlib
import struct
import sys
import tempfile
import textwrap
import unittest

import numpy as np

from goldsrc_gym import EngineWorkerConfig, EngineWorkerPool
from goldsrc_gym.agents.compare_original import compare, find_demos, report, save
from goldsrc_gym.envs.demo_file import MOMENT, read_demo
from goldsrc_gym.oracle.movement import STEP, judge
from goldsrc_gym.types import ActionCmd

DUCK, FORWARD = 4, 8

# A flat world without inertia: 320 units per second, and slower when ducked. The test sets how much slower.
WORLD = textwrap.dedent(
    """\
    import math, os, sys, time
    from goldsrc_gym.protocol import NamedSharedMemorySlot
    from goldsrc_gym.protocol.shm_layout import REQUEST_PLACE
    from goldsrc_gym.types import SlotFlags

    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if "=" in a)
    shm = NamedSharedMemorySlot(opts["qa-shm"], create=False)
    s = shm.buffer.slot
    READY = SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY
    if os.environ.get("CAN_PLACE", "1") == "1":
        READY |= SlotFlags.CAN_PLACE
    x = y = z = yaw = 0.0
    s.hud_scope_quads_drawn = 1
    s.health = 100
    s.map_stem = opts["map"].encode()
    s.slot_flags = int(READY)
    if "STARTS" in os.environ:
        open(os.environ["STARTS"], "a").write("x")
    end = time.perf_counter() + 60.0
    while time.perf_counter() < end:
        if s.req_seq == s.ack_seq:
            continue
        if s.reset_requested == REQUEST_PLACE:
            x, y, z = s.origin_g
            yaw = math.radians(s.view_angles_deg[0])
        else:
            yaw += math.radians(s.delta_yaw_deg)
            speed = 320.0 * s.forward_move * (float(os.environ["DUCKED"]) if s.button_mask & 4 else 1.0)
            vx, vy = speed * math.cos(yaw), speed * math.sin(yaw)
            x, y = x + vx * s.fixed_dt, y + vy * s.fixed_dt
            s.velocity_g[0], s.velocity_g[1] = vx, vy
        s.origin_g[0], s.origin_g[1], s.origin_g[2] = x, y, z
        if not s.skip_view:
            s.ray_depth_q16[0][0] = int(x) % 65536  # the picture shows where he stands
        s.level_transition_count = int(x > float(os.environ.get("LEVEL_ENDS_AT", "1e9")))
        s.ack_seq = s.req_seq
    """
)


def tick(origin, velocity, yaw, *, ducked=False, message=b"", kind=1, ms=10, health=100) -> bytes:  # type: ignore[no-untyped-def]
    """One tick as the original game writes it."""
    f = [0.0] * 58
    f[22:25], f[25:28], f[30] = velocity, origin, 12.0 if ducked else 28.0
    info = bytearray(struct.pack("<58f", *f))
    struct.pack_into("<i", info, 20 * 4, 1)  # on the ground
    struct.pack_into("<i", info, 35 * 4, health)
    keys = FORWARD | (DUCK if ducked else 0)
    command = struct.pack("<hBx6f2xH", 0, ms, 0.0, yaw, 0.0, 400.0, 0.0, 0.0, keys).ljust(52, b"\0")
    body = struct.pack("<f", 0.0) + bytes(info) + command
    return struct.pack("<Bfi", kind, 0.0, 0) + body.ljust(464, b"\0") + struct.pack("<i", len(message)) + message


def recording(maps: list[str], *, ticks: int = 400) -> bytes:
    """Somebody runs in a slow curve, and crouches in the second half of every map."""
    out = []
    for m in maps:
        x = y = 0.0
        out.append(tick((0, 0, 0), (0, 0, 0), 0.0, message=f"..maps/{m}.bsp..".encode(), kind=0))
        for i in range(ticks):
            ducked, yaw = i >= ticks // 2, i * 0.5
            speed = 320.0 / 3.0 if ducked else 320.0
            vx, vy = speed * np.cos(np.radians(yaw)), speed * np.sin(np.radians(yaw))
            x, y = x + vx * 0.01, y + vy * 0.01
            out.append(tick((x, y, 36.0), (vx, vy, 0.0), yaw, ducked=ducked))
    body = b"".join(out) + struct.pack("<Bfi", 5, 0.0, 0)
    head = struct.pack("<8sii260s260sii", b"HLDEMO", 5, 48, maps[0].encode(), b"valve", 0, 544 + len(body))
    return head + body + struct.pack("<i", 1) + struct.pack("<i64siifiii", 1, b"Playback", 0, 0, 1.0, 1, 544, len(body))


class TestCompareOriginal(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = pathlib.Path(tmp.name)
        (self.folder / "engine.py").write_text(WORLD, encoding="utf-8")
        self.demo = self.folder / "run.dem"
        self.demo.write_bytes(recording(["c1a0", "c1a1", "c1a2"]))

    def _engine(self, ducked: float, **env: str) -> EngineWorkerConfig:
        return EngineWorkerConfig(
            custom_command=[sys.executable, str(self.folder / "engine.py")], env={"DUCKED": str(ducked), **env}
        )

    def test_reads_who_did_what_where(self) -> None:
        parts = read_demo(self.demo)
        self.assertEqual([p.map for p in parts], ["c1a0", "c1a1", "c1a2"])
        m = parts[1].moments
        self.assertEqual(len(m), 400)
        self.assertAlmostEqual(float(m["origin"][0][0]), 3.2, places=3)
        self.assertAlmostEqual(float(m["yaw"][10]), 5.0, places=3)
        self.assertEqual((int(m["ms"][0]), int(m["buttons"][0]), int(m["buttons"][-1])), (10, FORWARD, FORWARD | DUCK))
        self.assertEqual((float(m["eye"][0]), float(m["eye"][-1]), float(m["forward"][0])), (28.0, 12.0, 400.0))

    def test_damaged_files_do_no_harm(self) -> None:
        whole = self.demo.read_bytes()
        cut = self.folder / "cut.dem"
        cut.write_bytes(whole[: len(whole) // 2])  # the game crashed while recording
        self.assertEqual([p.map for p in read_demo(cut)][0], "c1a0")
        broken = bytearray(whole)
        broken[60_000:60_400] = b"\xff" * 400
        cut.write_bytes(bytes(broken))
        self.assertLess(sum(len(p.moments) for p in read_demo(cut)), 1200)
        for junk in (b"", b"HLDEMO", b"PK\x03\x04" + b"\0" * 900, whole[:8] + b"\x09" + whole[9:]):
            cut.write_bytes(junk)
            with self.assertRaises(ValueError):
                read_demo(cut)

    def test_quiet_when_the_engine_moves_like_the_original(self) -> None:
        said: list[str] = []
        result = compare([self.demo], self._engine(1.0 / 3.0), workers=3, say=said.append)
        self.assertGreater(result.compared, 120)
        self.assertGreater(result.exact, 0.99)
        self.assertEqual(result.differences, [])
        self.assertEqual(result.places, [])
        self.assertIn("No kind of movement differs", report(result))
        self.assertIn("3 maps", said[0])

    def test_alarm_when_crouch_walking_is_too_fast(self) -> None:
        result = compare([self.demo], self._engine(0.5), workers=3, say=lambda _text: None)
        self.assertEqual([k.kind for k in result.differences], ["crouch walking"])
        found = result.differences[0]
        self.assertAlmostEqual(found.original_speed, 106.7, delta=0.2)
        self.assertAlmostEqual(found.engine_speed, 160.0, delta=0.2)
        self.assertEqual((found.maps, round(found.share, 2)), (3, 1.0))
        text = report(result, engine_build="abc")
        self.assertIn("**Crouch walking** differs in 100%", text)
        self.assertIn("107 units per second in the original, 160 in the engine", text)
        out = save(result, text, self.folder / "out")
        self.assertEqual(out.read_text(encoding="utf-8"), text)
        self.assertNotIn(str(self.folder), text + (self.folder / "out" / "movement.json").read_text(encoding="utf-8"))

    def test_an_old_engine_gives_a_clear_message(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "newer GoldSrc Reborn"):
            compare([self.demo], self._engine(0.5, CAN_PLACE="0"), workers=2, say=lambda _text: None)

    def test_waiting_next_to_a_level_change_does_not_take_forever(self) -> None:
        starts = self.folder / "starts.txt"
        self.demo.write_bytes(recording(["c1a0"], ticks=3000))
        world = self._engine(1.0 / 3.0, LEVEL_ENDS_AT="300", STARTS=str(starts))
        result = compare([self.demo], world, workers=1, say=lambda _text: None)
        self.assertGreater(result.compared, 10)
        self.assertEqual(result.differences, [])
        self.assertLess(len(starts.read_text()), 8)

    def test_files_without_play_are_left_out(self) -> None:
        said: list[str] = []
        (self.folder / "no.dem").write_bytes(b"nothing")
        self.assertEqual(len(find_demos([self.folder])), 2)
        self.assertGreater(compare(find_demos([self.folder]), self._engine(1.0 / 3.0), workers=3, say=said.append).compared, 0)
        self.assertTrue(any("no.dem" in text for text in said))
        with self.assertRaises(ValueError):
            compare([self.folder / "no.dem"], self._engine(1.0), say=said.append)

    def test_a_player_who_was_put_somewhere_goes_on_seeing(self) -> None:
        # The view was switched off for the move and never on again, so a bot trained with a frozen picture
        pool = EngineWorkerPool(1, self._engine(0.5))
        self.addCleanup(pool.close)
        pool.reset()
        worker = pool.workers[0]
        worker.place((1000.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0)
        self.assertEqual(int(worker.shm.buffer.read_observation().ray_depth_q16[0, 0]), 1000)
        for _ in range(5):
            pool.step([ActionCmd(forward_move=1.0, step_ticks=8)])
        self.assertGreater(int(worker.shm.buffer.read_observation().ray_depth_q16[0, 0]), 1000)


class TestMovementJudge(unittest.TestCase):
    def _steps(self, n: int = 90, maps: int = 3) -> np.ndarray:
        """Walks 25.6 units in 0.08 seconds, the same in both games."""
        s = np.zeros(n, dtype=STEP)
        s["map"] = [f"c1a{i % maps}" for i in range(n)]
        s["start"][:, 0] = np.arange(n) * 300.0  # far apart, so that no place counts twice
        s["original"] = s["start"] + [25.6, 0, 0]
        s["engine"] = s["original"]
        s["start_velocity"] = s["original_velocity"] = s["engine_velocity"] = [320, 0, 0]
        s["ground_before"] = s["ground_after"] = s["moves"] = True
        s["seconds"] = 0.08
        return s

    def test_needs_many_steps_on_several_maps(self) -> None:
        s = self._steps()
        self.assertEqual(judge(s).differences, [])
        s["engine"][:, 0] += 5.0
        self.assertEqual([k.kind for k in judge(s).differences], ["walking"])
        self.assertEqual(judge(s[:40]).differences, [])
        s["map"] = "c1a0"
        self.assertEqual(judge(s).differences, [], "one map may just be special")
        s = self._steps()
        s["engine"][::5, 0] += 5.0
        self.assertEqual(judge(s).differences, [], "one step in five is not how the engine moves")

    def test_other_surroundings_are_no_difference_in_movement(self) -> None:
        s = self._steps()
        s["engine"] = s["start"]  # a closed door
        s["start"][:, 0] = s["start"][0, 0]
        s["original"], s["engine"] = s["start"] + [25.6, 0, 0], s["start"]
        result = judge(s)
        self.assertEqual(result.differences, [])
        self.assertEqual({p.what for p in result.places}, {"something is in the way"})
        self.assertEqual(sum(p.steps for p in result.places), 90)
        s["original"], s["engine"] = s["start"], s["start"] - [0, 0, 2.56]  # stood on a crate that is not there
        result = judge(s)
        self.assertEqual((result.differences, result.places[0].what), ([], "a floor is missing"))

    def test_steps_that_say_nothing_are_left_out(self) -> None:
        for name in ("half_ducked", "jump_held_before", "hurt", "inside_solid"):
            s = self._steps()
            s["engine"][:, 0] += 5.0
            s[name] = True
            self.assertEqual((judge(s).compared, judge(s).differences), (0, []), name)
        s["inside_solid"], s["pushed"] = False, 20.0  # rides on a lift
        self.assertEqual(judge(s).compared, 0)

    def test_an_empty_recording(self) -> None:
        self.assertEqual(judge(np.zeros(0, dtype=STEP)).steps, 0)
        self.assertEqual(len(np.zeros(0, dtype=MOMENT)), 0)


if __name__ == "__main__":
    unittest.main()
