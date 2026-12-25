"""Control panel: live state, pause and stop, and access from this computer only."""

from __future__ import annotations

import base64
import http.client
import json
import pathlib
import tempfile
import threading
import time
import unittest
from unittest import mock
import uuid

import numpy as np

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
        self.watcher = RunWatcher(self.dir)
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
        self.watcher.sample()
        walls = np.array(self.watcher.plan("c1a0")["walls"]).reshape(-1, 2) * 16
        self.assertGreater(walls[:, 1].min(), 300)
        self.assertLess(walls[0, 0], 0)  # the left edge of the view is west
        self.assertEqual(self.watcher.plan("unknown"), {"walls": [], "visited": []})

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
        self.assertEqual(ask("GET", "/api/state", Host="evil.example")[0], 403)
        self.assertEqual(ask("GET", "/../pyproject.toml")[0], 404)
        self.assertEqual(ask("POST", "/api/control/stop")[0], 403)
        self.assertEqual(ask("POST", "/api/control/stop", **{"X-GoldSrc-Panel": "1", "Host": "evil.example"})[0], 403)
        self.assertFalse(self.live.control_path.exists())
        self.assertEqual(ask("POST", "/api/control/stop", **{"X-GoldSrc-Panel": "1"})[0], 200)
        self.assertEqual(ask("POST", "/api/control/nonsense", **{"X-GoldSrc-Panel": "1"})[0], 409)


if __name__ == "__main__":
    unittest.main()
