"""
Rank 4: Publishes what a training run is doing, and receives pause and stop requests.

Everything goes through two small files per run in the local cache folder. Watching is therefore
optional, works from another process, and cannot disturb the engines.
"""

from __future__ import annotations

import json
import os
import pathlib
import time
from typing import Any

SCHEMA = "goldsrc-gym.live-run.v1"


def default_runs_dir() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym" / "runs"


def _write_atomic(path: pathlib.Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader has the file open right now
            time.sleep(0.005)
    tmp.unlink(missing_ok=True)


def read_json(path: pathlib.Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class LiveRun:
    """The training side. Call `tick()` often: it is cheap and writes at most twice a second."""

    def __init__(self, segments: list[str], *, runs_dir: pathlib.Path | None = None, **facts: Any) -> None:
        folder = runs_dir or default_runs_dir()
        folder.mkdir(parents=True, exist_ok=True)
        name = f"run_{int(time.time())}_{os.getpid()}"
        self.path = folder / f"{name}.json"
        self.control_path = folder / f"{name}.control"
        self.stop_requested = False
        self._last_write = 0.0
        self._last_read = 0.0
        self.state: dict[str, Any] = {
            "schema": SCHEMA,
            "id": name,
            "started": time.time(),
            "status": "starting",
            "segments": segments,
            "engines": [],
            "history": [],
            "baselines": {},
            "bugs": [],
            "steps": 0,
            **facts,
        }
        self.publish()

    def publish(self, **changes: Any) -> None:
        self.state.update(changes)
        self.state["updated"] = time.time()
        self._last_write = time.perf_counter()
        _write_atomic(self.path, self.state)

    def tick(self, **changes: Any) -> None:
        self.state.update(changes)
        now = time.perf_counter()
        if now - self._last_write >= 0.5:
            self.publish()
        if now - self._last_read >= 0.25:
            self._last_read = now
            self._obey()

    def _obey(self) -> None:
        request = (read_json(self.control_path) or {}).get("action")
        status = self.state["status"]
        while request == "pause":
            self.publish(status="paused")
            time.sleep(0.2)
            request = (read_json(self.control_path) or {}).get("action")
        if self.state["status"] != status:
            self.publish(status=status)
        if request == "stop":
            self.stop_requested = True

    def close(self) -> None:
        self.publish(status="finished")
        self.control_path.unlink(missing_ok=True)
