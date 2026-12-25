"""
Rank 4: The small files between the living bot and the control panel: what he sees and thinks, how to wake him up,
the wish that he goes to sleep, and what his owner says to him.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time
from typing import Any

from goldsrc_gym.envs.live_run import _write_atomic, read_json

SCHEMA = "goldsrc-gym.aerzu.v1"
AWAKE_S = 12.0  # loading the next map takes a moment
MAX_WORDS = 400  # letters in one question


def live_file() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym" / "aerzu" / "live.json"


def write_state(path: pathlib.Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, {"schema": SCHEMA, "updated": time.time(), **state})


def last_state(path: pathlib.Path | None = None) -> dict[str, Any] | None:
    state = read_json(path or live_file())
    return state if state is not None and state.get("schema") == SCHEMA else None


class Bed:
    """Wakes him up the way he was started last time, and sends him to sleep."""

    def __init__(self, live: pathlib.Path | None = None) -> None:
        self.live = live or live_file()
        self.habit = self.live.with_name("wake-up.json")
        self.bell = self.live.with_name("sleep.json")
        self.log = self.live.with_name("awake.log")
        self._process: subprocess.Popen[bytes] | None = None

    def remember(self, arguments: list[str]) -> None:
        self.habit.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.habit, {"schema": SCHEMA, "arguments": arguments})

    def _arguments(self) -> list[str] | None:
        habit = read_json(self.habit) or {}
        arguments = habit.get("arguments")
        good = habit.get("schema") == SCHEMA and isinstance(arguments, list) and all(isinstance(a, str) for a in arguments)
        return arguments if good and arguments else None

    def state(self) -> dict[str, Any]:
        state = last_state(self.live)
        fresh = state is not None and state.get("status") in ("awake", "waking") and time.time() - state.get("updated", 0.0) < AWAKE_S
        waking = not (fresh and state is not None and state.get("status") == "awake") and self._is_starting()
        more = {"waking": waking, "can_wake": self._arguments() is not None}
        return {**state, **more, "active": True} if fresh and not waking and state is not None else {**more, "active": False}

    def _is_starting(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def wake_up(self) -> bool:
        arguments = self._arguments()
        if arguments is None or self.state()["active"] or self._is_starting():
            return False
        self.bell.unlink(missing_ok=True)
        with self.log.open("wb") as log:
            # Always this program, with the arguments its owner typed. Nothing comes from the web page.
            self._process = subprocess.Popen(
                [sys.executable, "-m", "goldsrc_gym.cli", "aerzu", *arguments],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )  # fmt: skip
        return True

    def good_night(self) -> bool:
        if not self.state()["active"]:
            return False
        self.bell.write_text(json.dumps({"at": time.time()}), encoding="utf-8")
        return True

    def say(self, text: str) -> bool:
        """Leave something for him to hear. Only while he is awake, so that nothing old waits for him."""
        text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
        if not text or len(text) > MAX_WORDS or not self.state()["active"]:
            return False
        _write_atomic(self.live.with_name(f"heard-{time.time_ns()}.json"), {"text": text})
        return True

    def listen(self) -> list[str]:
        """The bot asks this. Everything that was said since the last time, in order."""
        heard = []
        for path in sorted(self.live.parent.glob("heard-*.json")):
            text = (read_json(path) or {}).get("text")
            path.unlink(missing_ok=True)
            if isinstance(text, str) and text:
                heard.append(text[:MAX_WORDS])
        return heard

    def bell_rings(self) -> bool:
        """The bot asks this. A bell from before he woke up is thrown away in `wake_up` and at his start."""
        if not self.bell.is_file():
            return False
        self.bell.unlink(missing_ok=True)
        return True
