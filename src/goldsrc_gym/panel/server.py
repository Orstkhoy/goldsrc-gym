"""
Rank 7: Local control panel server.

Reads the engines' shared memory, which costs a running training nothing, and serves one page on
127.0.0.1. The only thing it can change is the run's pause and stop request.
"""

from __future__ import annotations

import base64
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import threading
import time
from typing import Any

import numpy as np

from goldsrc_gym.envs.live_run import SCHEMA, default_runs_dir, read_json
from goldsrc_gym.panel.inbox import BugInbox
from goldsrc_gym.protocol.shm_named import NamedSharedMemorySlot

PAGE = pathlib.Path(__file__).with_name("panel.html")
SAMPLE_S = 0.04  # engines run many times faster than real time
STALE_S = 15.0  # policy updates and map loads take a few seconds
PLAN_UNITS = 16.0  # size of one square of the floor plan
WALL_RANGE = 1200.0
FOV_X_DEG = 90.0
ACTIONS = ("pause", "resume", "stop")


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

    def __init__(self, runs_dir: pathlib.Path | None = None) -> None:
        self.runs_dir = runs_dir or default_runs_dir()
        self._lock = threading.Lock()
        self._run_file: pathlib.Path | None = None
        self._run: dict[str, Any] = {}
        self._views: list[_EngineView] = []
        self._segments: list[str] = []
        self._live: list[dict[str, Any]] = []
        self._plans: dict[str, dict[str, set[tuple[int, int]]]] = {}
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
            # Keep the previous state when the file is being replaced at this moment
            run = read_json(files[0])
            if run is None or run.get("schema") != SCHEMA:
                return
            if files[0] != self._run_file:
                self._detach()
                self._run_file, self._plans = files[0], {}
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

    def _is_active(self) -> bool:
        return self._run.get("status") != "finished" and time.time() - self._run.get("updated", 0.0) < STALE_S

    def _read(self, view: _EngineView) -> dict[str, Any]:
        s = view.shm.buffer.slot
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
        self._extend_plan(stem, x, y, yaw, pitch, depth, kind)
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

    def _extend_plan(
        self, stem: str, x: float, y: float, yaw: float, pitch: float, depth: np.ndarray, kind: np.ndarray
    ) -> None:
        plan = self._plans.setdefault(stem, {"walls": set(), "visited": set()})
        plan["visited"].add((int(x // 32), int(y // 32)))
        if abs(pitch) > 12.0:
            return
        row = depth.shape[0] // 2
        columns = np.arange(depth.shape[1])
        angle = np.radians(yaw + FOV_X_DEG * (0.5 - (columns + 0.5) / depth.shape[1]))
        hit = (kind[row] == 1) & (depth[row] < WALL_RANGE)
        wx = np.floor((x + np.cos(angle) * depth[row])[hit] / PLAN_UNITS).astype(int)
        wy = np.floor((y + np.sin(angle) * depth[row])[hit] / PLAN_UNITS).astype(int)
        plan["walls"].update(zip(wx.tolist(), wy.tolist()))

    def state(self) -> dict[str, Any]:
        with self._lock:
            if not self._run:
                return {"run": None, "active": False, "live": []}
            run = {k: v for k, v in self._run.items() if k != "segments"}
            return {"run": run, "active": self._is_active(), "live": self._live, "maps": sorted(self._plans)}

    def plan(self, stem: str) -> dict[str, Any]:
        with self._lock:
            plan = self._plans.get(stem, {"walls": set(), "visited": set()})
            return {k: [c for p in v for c in p] for k, v in plan.items()}

    def request(self, action: str) -> bool:
        with self._lock:
            if action not in ACTIONS or self._run_file is None or not self._is_active():
                return False
            self._run_file.with_suffix(".control").write_text(json.dumps({"action": action}), encoding="utf-8")
            return True


class PanelServer(ThreadingHTTPServer):
    """Serves the page to this computer only."""

    daemon_threads = True

    def __init__(self, watcher: RunWatcher, port: int = 8765, *, inbox: BugInbox | None = None) -> None:
        self.watcher = watcher
        self.inbox = inbox
        super().__init__(("127.0.0.1", port), _Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"


class _Handler(BaseHTTPRequestHandler):
    server: PanelServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _trusted(self) -> bool:
        # Other websites can reach local servers through the browser. Refuse foreign host names.
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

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
            self._send(200, PAGE.read_bytes(), "text/html")
        elif self.path == "/api/state":
            self._json(200, self.server.watcher.state())
        elif self.path.startswith("/api/plan/"):
            self._json(200, self.server.watcher.plan(self.path.removeprefix("/api/plan/")))
        elif self.path == "/api/bugs" and self.server.inbox is not None:
            self._json(200, self.server.inbox.listing())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        # A custom header cannot be sent by another website without permission, which is never given.
        if not self._trusted() or self.headers.get("X-GoldSrc-Panel") != "1":
            self._json(403, {"error": "refused"})
            return
        ok = self._act(self.path.split("/")[1:])
        self._json(200 if ok else 409, {"ok": ok})

    def _act(self, parts: list[str]) -> bool:
        inbox = self.server.inbox
        match parts:
            case ["api", "control", action]:
                return self.server.watcher.request(action)
            case ["api", "bugs", bug_id, "watch"] if inbox is not None:
                return inbox.watch(bug_id)
            case ["api", "bugs", bug_id, "verdict", verdict] if inbox is not None:
                return inbox.judge(bug_id, verdict)
        return False
