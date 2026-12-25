"""Control panel: live state, pause and stop, and access from this computer only."""

from __future__ import annotations

import base64
import http.client
import json
import os
import pathlib
import tempfile
import threading
import time
import unittest
from unittest import mock
import uuid

import numpy as np

from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.live_run import LiveRun
from goldsrc_gym.panel import PanelServer, RunWatcher
from goldsrc_gym.protocol import NamedSharedMemorySlot


class TestPanel(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        name = f"gsr_panel_{uuid.uuid4().hex[:8]}"
        self.shm = NamedSharedMemorySlot(name, create=True)
        self.addCleanup(self.shm.close, unlink=True)
        self.live = LiveRun([name], runs_dir=self.dir, map="c1a0", total_steps=1000)
        self.watcher = RunWatcher(self.dir, Atlas(self.dir / "maps"))
        self.addCleanup(self.watcher.close)

    def _place(self, x: float, y: float, yaw: float, depth_units: float, tick: int = 1, stem: bytes = b"c1a0") -> None:
        s = self.shm.buffer.slot
        s.origin_g[0], s.origin_g[1], s.view_angles_deg[0] = x, y, yaw
        s.map_stem, s.total_sim_ticks, s.health = stem, tick, 100
        np.ctypeslib.as_array(s.ray_depth_q16)[:] = round(depth_units / 4096 * 65535)
        np.ctypeslib.as_array(s.ray_mat_entity)[:] = 1

    def test_shows_what_the_engine_does(self) -> None:
        self._place(100.0, 200.0, 0.0, 512.0)
        self.shm.buffer.slot.forward_move = 1.0
        self.watcher.sample()
        state = self.watcher.state()
        self.assertTrue(state["active"])
        (engine,) = state["live"]
        self.assertEqual((engine["map"], engine["x"], engine["y"], engine["health"]), ("c1a0", 100, 200, 100))
        self.assertEqual(engine["action"]["forward"], 1.0)
        self.assertEqual(len(base64.b64decode(engine["depth"])), 32 * 18)
        json.dumps(state)
        self.assertNotIn("segments", state["run"])

    def test_floor_plan_puts_walls_where_the_view_points(self) -> None:
        self._place(0.0, 0.0, 90.0, 512.0)  # looking north
        np.ctypeslib.as_array(self.shm.buffer.slot.ray_depth_q16)[:, 32:] = 65535  # nothing on the right half
        self.watcher.sample()
        walls = np.array(self.watcher.plan("c1a0")["walls"]).reshape(-1, 3) * 16
        self.assertGreater(walls[:, 1].min(), 300)
        self.assertLess(walls[:, 0].max(), 0, "the left half of the view is west")
        self.assertEqual(self.watcher.plan("unknown"), {"walls": [], "visited": []})

    def test_maps_are_remembered_after_a_restart(self) -> None:
        self._place(0.0, 0.0, 90.0, 512.0)
        self.watcher.sample()
        self.watcher.close()
        again = RunWatcher(self.dir, Atlas(self.dir / "maps"))
        self.assertEqual([m["map"] for m in again.maps()], ["c1a0"])
        self.assertEqual(sorted(again.plan("c1a0")["walls"]), sorted(self.watcher.plan("c1a0")["walls"]))
        (self.dir / "maps" / "broken.json").write_text("{", encoding="utf-8")
        self.assertEqual(len(Atlas(self.dir / "maps").listing()), 1)

    def test_plan_is_only_drawn_from_finished_views(self) -> None:
        s = self.shm.buffer.slot
        self._place(0.0, 0.0, 0.0, 512.0)
        s.skip_view = 1  # a replay moves the player, but the view is an old one
        self.watcher.sample()
        s.skip_view, s.req_seq = 0, int(s.ack_seq) + 1  # the engine is working right now
        self.watcher.sample()
        self.assertEqual(self.watcher.maps(), [])
        s.ack_seq = s.req_seq
        self.watcher.sample()
        self.assertEqual(len(self.watcher.maps()), 1)

    def test_floor_and_ceiling_are_not_drawn_as_walls(self) -> None:
        # A bot 64 units above the floor in a large hall, whose walls are 1000 units away
        slopes = -(np.arange(18) + 0.5 - 9) / 18 * 60.0
        for pitch in (-20.0, -9.0, 0.0, 9.0, 20.0):
            down = np.radians(np.maximum(-(slopes - pitch), 0.01))
            depth = np.minimum(1000.0, 64.0 / np.sin(down))[:, None].repeat(32, axis=1)
            atlas = Atlas(self.dir / f"maps{pitch}")
            atlas.extend("c1a0", (0.0, 0.0, 0.0), 0.0, pitch, depth, np.ones((18, 32), dtype=np.uint8))
            walls = np.array(atlas.plan("c1a0")["walls"]).reshape(-1, 3)[:, :2] * 16.0
            self.assertGreater(len(walls), 0, pitch)
            self.assertGreater(np.hypot(*walls.T).min(), 950.0, pitch)

    def test_two_programs_saving_the_same_map_are_merged(self) -> None:
        view, kind = np.full((1, 32), 100.0), np.ones((1, 32), dtype=np.uint8)
        hunt, training = Atlas(self.dir / "maps"), Atlas(self.dir / "maps")
        for atlas, x in ((hunt, 0.0), (training, 3200.0)):
            atlas.extend("c1a0", (x, 0.0, 0.0), 0.0, 0.0, view, kind)
        hunt.save(force=True)
        path = self.dir / "maps" / "c1a0.json"
        first = path.stat().st_mtime_ns
        training.save(force=True)
        os.utime(path, ns=(first, first))  # quick saves can carry the same time
        hunt.extend("c1a0", (0.0, 3200.0, 0.0), 0.0, 0.0, view, kind)
        hunt.save(force=True)
        self.assertEqual(Atlas(self.dir / "maps").listing()[0]["places"], 3)

    def test_many_programs_saving_at_once_lose_nothing(self) -> None:
        view, kind = np.full((1, 32), 100.0), np.ones((1, 32), dtype=np.uint8)

        def work(row: int) -> None:
            atlas = Atlas(self.dir / "maps")
            for step in range(15):
                atlas.extend("c1a0", (320.0 * step, 320.0 * row, 0.0), 0.0, 0.0, view, kind)
                atlas.save(force=True)

        threads = [threading.Thread(target=work, args=(row,)) for row in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(Atlas(self.dir / "maps").listing()[0]["places"], 60)
        self.assertEqual([p.name for p in (self.dir / "maps").iterdir()], ["c1a0.json"], "nothing is left lying around")

    def test_lock_of_a_killed_program_does_not_block_forever(self) -> None:
        (self.dir / "maps").mkdir()
        lock = self.dir / "maps" / ".lock"
        lock.touch()
        os.utime(lock, (time.time() - 3600, time.time() - 3600))
        atlas = Atlas(self.dir / "maps")
        atlas.extend("c1a0", (0.0, 0.0, 0.0), 0.0, 0.0, np.full((1, 32), 100.0), np.ones((1, 32), dtype=np.uint8))
        atlas.save(force=True)
        self.assertEqual(len(Atlas(self.dir / "maps").listing()), 1)

    def test_panel_only_shows_maps_when_the_run_records_them_itself(self) -> None:
        self._place(0.0, 0.0, 0.0, 512.0)
        self.live.publish(records_maps=True)
        self.watcher.sample()
        self.assertEqual(self.watcher.maps(), [])
        other = Atlas(self.dir / "maps")
        other.extend("c1a0", (0.0, 0.0, 0.0), 0.0, 0.0, np.full((1, 32), 100.0), np.ones((1, 32), dtype=np.uint8))
        other.save(force=True)
        self.assertEqual([m["map"] for m in self.watcher.maps()], ["c1a0"])

    def test_floors_are_kept_apart_and_bad_names_ignored(self) -> None:
        atlas = Atlas(self.dir / "maps")
        view, kind = np.full((18, 32), 100.0), np.ones((18, 32), dtype=np.uint8)
        for z in (0.0, 500.0):
            atlas.extend("c1a0", (0.0, 0.0, z), 0.0, 0.0, view, kind)
        atlas.extend("../secret", (0.0, 0.0, 0.0), 0.0, 0.0, view, kind)
        self.assertEqual(set(atlas.plan("c1a0")["visited"][2::3]), {0, 3})
        self.assertEqual(len(atlas.listing()), 1)

    def test_trail_restarts_with_the_episode(self) -> None:
        for tick, x in ((10, 0.0), (20, 50.0), (30, 100.0)):
            self._place(x, 0.0, 0.0, 100.0, tick)
            self.watcher.sample()
        self.assertEqual(len(self.watcher._views[0].trail), 3)
        self._place(0.0, 0.0, 0.0, 100.0, tick=0)
        self.watcher.sample()
        self.assertEqual(len(self.watcher._views[0].trail), 1)

    def test_pause_resume_and_stop(self) -> None:
        self.watcher.sample()
        self.assertTrue(self.watcher.request("pause"))
        done = threading.Event()

        def work() -> None:
            time.sleep(0.3)
            self.live.tick(status="training")
            done.set()

        thread = threading.Thread(target=work)
        thread.start()
        self.assertFalse(done.wait(1.0), "a paused run waits")
        self.watcher.sample()
        self.assertEqual(self.watcher.state()["run"]["status"], "paused")
        self.assertTrue(self.watcher.request("resume"))
        self.assertTrue(done.wait(3.0))
        thread.join()
        self.assertEqual(self.live.state["status"], "training")
        self.assertFalse(self.live.stop_requested)

        self.watcher.request("stop")
        time.sleep(0.3)
        self.live.tick()
        self.assertTrue(self.live.stop_requested)
        self.assertFalse(self.watcher.request("format-disk"))

    def test_a_finished_test_run_does_not_hide_the_one_that_is_going(self) -> None:
        newer = LiveRun([], runs_dir=self.dir, map="c1a1")
        newer.path = newer.path.with_name("run_9999999999_1.json")
        newer.close()
        self.live.publish()  # both started in the same second and share a file name
        self.watcher.sample()
        self.assertEqual(self.watcher.state()["run"]["map"], "c1a0")

    def test_finished_run_cannot_be_controlled(self) -> None:
        self.live.close()
        self.watcher.sample()
        self.assertFalse(self.watcher.state()["active"])
        self.assertFalse(self.watcher.request("stop"))

    def test_only_this_computer_and_this_page_have_access(self) -> None:
        self.watcher.sample()
        with mock.patch("socket.getfqdn", side_effect=AssertionError("slow name lookup")):
            server = PanelServer(self.watcher, port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.assertEqual(server.server_address[0], "127.0.0.1")
        port = server.server_address[1]

        def ask(method: str, path: str, **headers: str) -> tuple[int, bytes]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(method, path, headers=headers)
            response = conn.getresponse()
            body = response.read()
            conn.close()
            return response.status, body

        status, page = ask("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"GoldSrc Gym", page)
        self.assertEqual(ask("GET", "/api/state")[0], 200)
        self.assertEqual(ask("GET", "/api/maps")[0], 200)
        self.assertEqual(ask("GET", "/api/state", Host="evil.example")[0], 403)
        self.assertEqual(ask("GET", "/../pyproject.toml")[0], 404)
        self.assertEqual(ask("POST", "/api/control/stop")[0], 403)
        self.assertEqual(ask("POST", "/api/control/stop", **{"X-GoldSrc-Panel": "1", "Host": "evil.example"})[0], 403)
        self.assertFalse(self.live.control_path.exists())
        self.assertEqual(ask("POST", "/api/control/stop", **{"X-GoldSrc-Panel": "1"})[0], 200)
        self.assertEqual(ask("POST", "/api/control/nonsense", **{"X-GoldSrc-Panel": "1"})[0], 409)


if __name__ == "__main__":
    unittest.main()
