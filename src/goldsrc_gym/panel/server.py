"""
Rank 7: Local control panel server.

Reads the engines' shared memory, which costs a running training nothing, and serves one page on
127.0.0.1. A second server can serve phones in the home network, but only with a secret key.
"""

from __future__ import annotations

import base64
from collections import deque
import hmac
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
from socketserver import TCPServer
import threading
import time
from typing import Any

import numpy as np

from goldsrc_gym.envs.aerzu_file import MAX_WORDS, Bed
from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.classroom import Classroom
from goldsrc_gym.envs.live_run import SCHEMA, default_runs_dir, read_json
from goldsrc_gym.panel.inbox import BugInbox
from goldsrc_gym.panel.issues import IssueError
from goldsrc_gym.panel.phone import is_home_address
from goldsrc_gym.protocol.shm_named import NamedSharedMemorySlot

PAGE = pathlib.Path(__file__).with_name("panel.html")
AERZU_SCRIPT = pathlib.Path(__file__).with_name("aerzu.js")
SAMPLE_S = 0.04  # engines run many times faster than real time
STALE_S = 15.0  # policy updates and map loads take a few seconds
ACTIONS = ("pause", "resume", "stop")
COOKIE = "gsr_panel"
COOKIE_S = 180 * 24 * 3600


class _EngineView:
    """Follows one engine by sampling its shared memory."""

    def __init__(self, segment: str) -> None:
        self.shm = NamedSharedMemorySlot(segment, create=False)
        self.trail: deque[tuple[int, int]] = deque(maxlen=900)
        self.last_tick = -1
        self.last_map = ""

    def close(self) -> None:
        self.shm.close(unlink=False)


class RunWatcher:
    """Finds the newest run, samples its engines, and draws a floor plan from what they see."""

    def __init__(self, runs_dir: pathlib.Path | None = None, atlas: Atlas | None = None) -> None:
        self.atlas = atlas or Atlas()
        self.runs_dir = runs_dir or default_runs_dir()
        self._lock = threading.Lock()
        self._run_file: pathlib.Path | None = None
        self._run: dict[str, Any] = {}
        self._views: list[_EngineView] = []
        self._segments: list[str] = []
        self._live: list[dict[str, Any]] = []
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="gsr-panel", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._closing.set()
        if self._thread.is_alive():
            self._thread.join(2.0)
        with self._lock:
            self._detach()
            self.atlas.save(force=True)

    def _loop(self) -> None:
        while not self._closing.is_set():
            self.sample()
            self._closing.wait(SAMPLE_S)

    def _detach(self) -> None:
        for view in self._views:
            view.close()
        self._views, self._live, self._segments = [], [], []

    def sample(self) -> None:
        files = sorted(self.runs_dir.glob("run_*.json"), key=lambda p: p.name, reverse=True)
        with self._lock:
            if not files:
                return
            # The newest run that is still going, otherwise the newest one. A file can be busy for a moment.
            found = [(path, run) for path in files[:8] if (run := read_json(path)) is not None and run.get("schema") == SCHEMA]
            if not found:
                return
            path, run = next((f for f in found if self._is_going(f[1])), found[0])
            if path != self._run_file:
                self._detach()
                self._run_file = path
            self._run = run
            if not self._is_active():
                self._detach()
                return
            if run["segments"] != self._segments:  # a bug hunt starts new engines for every map
                self._detach()
                self._segments = list(run["segments"])
            if not self._views:
                try:
                    for segment in run["segments"]:
                        self._views.append(_EngineView(segment))
                except (OSError, ValueError):
                    self._detach()
                    return
            self._live = [self._read(view) for view in self._views]
            self.atlas.save()

    @staticmethod
    def _is_going(run: dict[str, Any]) -> bool:
        return run.get("status") != "finished" and time.time() - run.get("updated", 0.0) < STALE_S

    def _is_active(self) -> bool:
        return self._is_going(self._run)

    def _read(self, view: _EngineView) -> dict[str, Any]:
        s = view.shm.buffer.slot
        request, answer = int(s.req_seq), int(s.ack_seq)
        x, y, z = (float(v) for v in s.origin_g)
        yaw, pitch = float(s.view_angles_deg[0]), float(s.view_angles_deg[1])
        stem = bytes(s.map_stem).split(b"\0", 1)[0].decode("ascii", "replace")
        tick = int(s.total_sim_ticks)
        if tick < view.last_tick or stem != view.last_map:
            view.trail.clear()
        view.last_tick, view.last_map = tick, stem
        point = (round(x), round(y))
        if not view.trail or view.trail[-1] != point:
            view.trail.append(point)

        depth = np.ctypeslib.as_array(s.ray_depth_q16)[::2, ::2].astype(np.float32) * (4096.0 / 65535.0)
        kind = np.ctypeslib.as_array(s.ray_mat_entity)[::2, ::2] & 0x0F
        # Only draw from a finished view. While the engine works, position, map and view may not belong
        # together, and a replay moves the player without refreshing the view.
        settled = request == answer == int(s.ack_seq) == int(s.req_seq) and not s.skip_view
        if settled and not self._run.get("records_maps"):
            self.atlas.extend(stem, (x, y, z), yaw, pitch, depth, kind)
        shade = np.clip(255.0 * np.log1p(depth / 16.0) / np.log1p(256.0), 0, 255).astype(np.uint8)
        return {
            "map": stem,
            "x": round(x),
            "y": round(y),
            "z": round(z),
            "yaw": round(yaw, 1),
            "tick": tick,
            "health": int(s.health),
            "speed": round(float(np.hypot(s.velocity_g[0], s.velocity_g[1]))),
            "wedged": int(s.all_solid_ticks) >= 8,
            "action": {
                "forward": round(float(s.forward_move), 1),
                "side": round(float(s.side_move), 1),
                "turn": round(float(s.delta_yaw_deg), 1),
                "look": round(float(s.delta_pitch_deg), 1),
                "buttons": int(s.button_mask),
            },
            "trail": [c for p in list(view.trail)[::2] for c in p],
            "depth": base64.b64encode(shade.tobytes()).decode("ascii"),
            "kind": base64.b64encode(kind.astype(np.uint8).tobytes()).decode("ascii"),
        }

    def state(self) -> dict[str, Any]:
        with self._lock:
            if not self._run:
                return {"run": None, "active": False, "live": []}
            run = {k: v for k, v in self._run.items() if k != "segments"}
            return {"run": run, "active": self._is_active(), "live": self._live}

    def plan(self, stem: str) -> dict[str, Any]:
        with self._lock:
            return self.atlas.plan(stem)

    def maps(self) -> list[dict[str, Any]]:
        with self._lock:
            self.atlas.refresh()
            return self.atlas.listing()

    def request(self, action: str) -> bool:
        with self._lock:
            if action not in ACTIONS or self._run_file is None or not self._is_active():
                return False
            self._run_file.with_suffix(".control").write_text(json.dumps({"action": action}), encoding="utf-8")
            return True


class PanelServer(ThreadingHTTPServer):
    """
    Serves the page to this computer only, or with a `key` to phones in the home network that know it.

    A phone can look, judge bugs, pause and resume. Stopping a run, starting the game and posting to GitHub need
    this computer.
    """

    daemon_threads = True

    def __init__(
        self,
        watcher: RunWatcher,
        port: int = 8765,
        *,
        inbox: BugInbox | None = None,
        classroom: Classroom | None = None,
        host: str = "127.0.0.1",
        key: str | None = None,
    ) -> None:
        if not is_home_address(host):
            raise ValueError(f"{host} is not an address in a home network")
        if not host.startswith("127.") and not key:
            raise ValueError("Other devices need a key")
        self.watcher = watcher
        self.inbox = inbox
        self.key = key
        self.bed = Bed()
        self.classroom = classroom
        super().__init__((host, port), _Handler)

    def server_bind(self) -> None:
        # `HTTPServer` looks up the network name of the computer here, which can take half a minute on macOS
        TCPServer.server_bind(self)
        self.server_name, self.server_port = str(self.server_address[0]), self.server_address[1]

    @property
    def url(self) -> str:
        return f"http://{self.server_name}:{self.server_port}/"

    @property
    def phone_link(self) -> str:
        """Everything after `#` stays in the phone's browser and never shows up in a request or a log."""
        return f"{self.url}#key={self.key}"


class _Handler(BaseHTTPRequestHandler):
    server: PanelServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _trusted(self) -> bool:
        # Other websites can reach local servers through the browser. Refuse foreign host names.
        host, port = self.server.server_name, self.server.server_port
        known = (f"{host}:{port}", f"localhost:{port}") if host == "127.0.0.1" else (f"{host}:{port}",)
        return self.headers.get("Host") in known

    def _is_key(self, text: str) -> bool:
        return self.server.key is not None and hmac.compare_digest(text.encode("utf-8"), self.server.key.encode("utf-8"))

    def _may_enter(self) -> bool:
        if self.server.key is None:
            return True
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", "")).get(COOKIE)
        except CookieError:
            return False
        return cookie is not None and self._is_key(cookie.value)

    def _enter(self) -> None:
        """Swap the key from the link for a cookie that scripts cannot read and other websites cannot use."""
        size = self.headers.get("Content-Length", "")
        text = self.rfile.read(int(size)).decode("utf-8", "replace") if size.isdigit() and int(size) <= 200 else ""
        if not self._is_key(text):
            time.sleep(0.5)
            self._json(401, {"error": "wrong key"})
            return
        body = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Set-Cookie", f"{COOKIE}={self.server.key}; Path=/; Max-Age={COOKIE_S}; HttpOnly; SameSite=Strict")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: Any) -> None:
        self._send(code, json.dumps(payload, separators=(",", ":")).encode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if not self._trusted():
            self._json(403, {"error": "unknown host"})
        elif self.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html")  # the empty page. All data needs the key
        elif self.path == "/aerzu.js":
            self._send(200, AERZU_SCRIPT.read_bytes(), "text/javascript")  # no data either
        elif not self._may_enter():
            self._json(401, {"error": "open the link again"})
        elif self.path == "/api/aerzu":
            lesson = self.server.classroom.state() if self.server.classroom is not None else None
            self._json(200, {**self.server.bed.state(), "lesson": lesson, "phone": self.server.key is not None})
        elif self.path == "/api/state":
            self._json(200, {**self.server.watcher.state(), "phone": self.server.key is not None})
        elif self.path.startswith("/api/plan/"):
            self._json(200, self.server.watcher.plan(self.path.removeprefix("/api/plan/")))
        elif self.path == "/api/maps":
            self._json(200, self.server.watcher.maps())
        elif self.path.startswith("/api/issue-preview/") and self.server.inbox is not None and self.server.key is None:
            preview = self.server.inbox.preview_issue(self.path.removeprefix("/api/issue-preview/"))
            self._json(200 if preview else 404, preview or {"error": "not found"})
        elif self.path == "/api/bugs" and self.server.inbox is not None:
            only_here = {} if self.server.key is None else {"can_watch": False, "issue_repo": None}
            self._json(200, {**self.server.inbox.listing(), **only_here})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        # A custom header cannot be sent by another website without permission, which is never given.
        if not self._trusted() or self.headers.get("X-GoldSrc-Panel") != "1":
            self._json(403, {"error": "refused"})
            return
        parts = self.path.split("/")[1:]
        if self.server.key is not None:
            if parts == ["api", "enter"]:
                self._enter()
                return
            if not self._may_enter():
                self._json(401, {"error": "open the link again"})
                return
            allowed = (["api", "control", "pause"], ["api", "control", "resume"], ["api", "aerzu", "say"])
            if parts not in allowed and parts[3:4] != ["verdict"]:
                self._json(403, {"error": "only on the computer itself"})
                return
        if len(parts) == 4 and parts[:2] == ["api", "bugs"] and parts[3] == "issue" and self.server.inbox is not None:
            try:
                self._json(200, {"ok": True, "url": self.server.inbox.create_issue(parts[2])})
            except IssueError as exc:
                self._json(409, {"ok": False, "error": str(exc)})
            return
        if parts == ["api", "aerzu", "say"]:
            size = self.headers.get("Content-Length", "")
            text = self.rfile.read(int(size)).decode("utf-8", "replace") if size.isdigit() and int(size) <= 4 * MAX_WORDS else ""
            ok = self.server.bed.say(text)
            self._json(200 if ok else 409, {"ok": ok})
            return
        ok = self._act(parts)
        self._json(200 if ok else 409, {"ok": ok})

    def _act(self, parts: list[str]) -> bool:
        inbox = self.server.inbox
        match parts:
            case ["api", "aerzu", "wake"]:
                return self.server.bed.wake_up()
            case ["api", "aerzu", "teach" | "teach-again" as what] if self.server.classroom is not None:
                return self.server.classroom.begin(again=what == "teach-again")
            case ["api", "aerzu", "sleep"]:
                return self.server.bed.good_night()
            case ["api", "control", action]:
                return self.server.watcher.request(action)
            case ["api", "bugs", bug_id, "watch"] if inbox is not None:
                return inbox.watch(bug_id)
            case ["api", "bugs", bug_id, "verdict", verdict] if inbox is not None:
                return inbox.judge(bug_id, verdict)
        return False
