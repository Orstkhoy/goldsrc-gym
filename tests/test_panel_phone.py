"""The panel on a phone: useful with the key, and closed to everyone else."""

from __future__ import annotations

import http.client
import json
import pathlib
import tempfile
import threading
import unittest
from unittest import mock

from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.bug_store import BugReport, BugStore
from goldsrc_gym.envs.live_run import LiveRun
from goldsrc_gym.panel import BugInbox, IssueTracker, PanelServer, RunWatcher
from goldsrc_gym.panel.phone import home_address, is_home_address, load_key
from goldsrc_gym.types import ActionCmd

KEY = "correct-horse-battery-staple"
OWN = {"X-GoldSrc-Panel": "1"}


class TestPhone(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.live = LiveRun([], map="c1a0", kind="hunt", runs_dir=self.dir / "runs")
        self.addCleanup(self.live.close)
        self.watcher = RunWatcher(self.dir / "runs", Atlas(self.dir / "maps"))
        self.watcher.sample()
        self.store = BugStore(self.dir / "bugs")
        self.bug = self.store.add(
            BugReport(
                rule="L1_HULL_ALL_SOLID", map="c1a0c", at=(1.0, 2.0, 3.0), start_map="c1a0c", trace=[ActionCmd()],
                severity="The player cannot continue", escape="0 of 8 players got free.", replays="3 of 3",
                needed_actions=0, original_actions=9, engine_build="x", summary="s",
            )
        )
        game = self.dir / "game.exe"
        game.touch()
        inbox = BugInbox(self.store, game_bin=game, game_dir=self.dir, issues=IssueTracker("someone/engine"))
        self.assertTrue(inbox.listing()["can_watch"])
        self.server = PanelServer(self.watcher, port=0, inbox=inbox, key=KEY)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def _ask(self, method: str, path: str, body: str | None = None, **headers: str) -> tuple[int, bytes, str]:
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        self.addCleanup(conn.close)
        conn.request(method, path, body=body, headers={k.replace("_", "-"): v for k, v in headers.items()})
        response = conn.getresponse()
        return response.status, response.read(), response.getheader("Set-Cookie", "")

    def _cookie(self) -> str:
        status, _, cookie = self._ask("POST", "/api/enter", KEY, **OWN)
        self.assertEqual(status, 200)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        return cookie.split(";")[0]

    def test_strangers_see_and_change_nothing(self) -> None:
        self.assertNotIn(b"c1a0c", self._ask("GET", "/")[1], "the page itself holds no data")
        for cookie in ({}, {"Cookie": "gsr_panel=wrong"}, {"Cookie": "gsr_panel="}, {"Cookie": f"other={KEY}"}):
            for path in ("/api/state", "/api/bugs", "/api/maps", "/api/plan/c1a0", f"/api/issue-preview/{self.bug.id}", "/x"):
                status, body, _ = self._ask("GET", path, **cookie)
                self.assertEqual((status, b"c1a0c" in body), (401, False), path)
            for path in (f"/api/bugs/{self.bug.id}/verdict/real", "/api/control/pause", "/api/control/stop"):
                self.assertEqual(self._ask("POST", path, **OWN, **cookie)[0], 401, path)
        with mock.patch("goldsrc_gym.panel.server.time.sleep"):
            for text in ("", "wrong", KEY + "x", KEY * 20):
                self.assertEqual(self._ask("POST", "/api/enter", text, **OWN)[0], 401)
        self.assertEqual(self._ask("POST", "/api/enter", KEY)[0], 403, "another website cannot log a phone in")
        self.assertIsNone(self.store.all()[0].verdict)
        self.assertFalse(self.live.control_path.exists())

    def test_phone_with_the_key_can_look_judge_and_pause(self) -> None:
        mine = {"Cookie": self._cookie()}
        self.assertTrue(json.loads(self._ask("GET", "/api/state", **mine)[1])["phone"])
        bugs = json.loads(self._ask("GET", "/api/bugs", **mine)[1])
        self.assertEqual((len(bugs["bugs"]), bugs["can_watch"], bugs["issue_repo"]), (1, False, None))
        self.assertEqual(self._ask("POST", f"/api/bugs/{self.bug.id}/verdict/real", **OWN, **mine)[0], 200)
        self.assertEqual(self.store.all()[0].verdict, "real")
        self.assertEqual(self._ask("POST", "/api/control/pause", **OWN, **mine)[0], 200)
        self.assertIn("pause", self.live.control_path.read_text(encoding="utf-8"))

    def test_phone_cannot_stop_runs_start_the_game_or_post_issues(self) -> None:
        mine = {"Cookie": self._cookie()}
        self.store.judge(self.bug.id, "real")
        with mock.patch.object(BugInbox, "watch") as watch, mock.patch.object(BugInbox, "create_issue") as post:
            for path in ("/api/control/stop", f"/api/bugs/{self.bug.id}/watch", f"/api/bugs/{self.bug.id}/issue"):
                self.assertEqual(self._ask("POST", path, **OWN, **mine)[0], 403, path)
            self.assertEqual(self._ask("GET", f"/api/issue-preview/{self.bug.id}", **mine)[0], 404)
        watch.assert_not_called()
        post.assert_not_called()
        self.assertFalse(self.live.control_path.exists())

    def test_other_websites_cannot_use_the_phones_access(self) -> None:
        mine = {"Cookie": self._cookie()}
        self.assertEqual(self._ask("GET", "/api/bugs", Host="evil.example", **mine)[0], 403)
        self.assertEqual(self._ask("POST", f"/api/bugs/{self.bug.id}/verdict/real", **mine)[0], 403)

    def test_never_open_without_a_key_or_to_the_internet(self) -> None:
        for host in ("192.168.178.20", "10.0.0.5"):
            with self.assertRaisesRegex(ValueError, "need a key"):
                PanelServer(self.watcher, port=0, host=host)
        for host in ("0.0.0.0", "8.8.8.8", "25.1.2.3", "169.254.3.4", "example.com", ""):
            self.assertFalse(is_home_address(host), host)
            with self.assertRaisesRegex(ValueError, "not an address in a home network"):
                PanelServer(self.watcher, port=0, host=host, key=KEY)
        found = home_address()
        self.assertTrue(found is None or is_home_address(found))

    def test_key_stays_until_a_new_one_is_wanted(self) -> None:
        path = self.dir / "key.txt"
        key = load_key(path)
        self.assertGreaterEqual(len(key), 22)
        self.assertEqual(load_key(path), key)
        self.assertNotEqual(load_key(path, new=True), key)
        self.assertTrue(self.server.phone_link.endswith(f"/#key={KEY}"))


if __name__ == "__main__":
    unittest.main()
