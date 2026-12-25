"""
Rank 4: Lessons from a person. Starts the original game on a map where the bot needs help, lets the game record what the
person does, and turns the recording into ways as soon as they stop.

The game writes its recording into its own folder. Nothing else in there is changed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
import pathlib
import re
import subprocess
import sys
import threading
import time
from typing import Any

from goldsrc_gym.envs.demo_file import read_demo
from goldsrc_gym.envs.live_run import _write_atomic, read_json
from goldsrc_gym.envs.map_things import read_things
from goldsrc_gym.envs.ways import FRIEND, WayBook, is_finished, ways_of

HALF_LIFE = "70"  # its number on Steam
GAME_PROGRAM = "hl.exe"
PREFIX = "aerzu_"
START_S = 90.0  # the game may need that long to open
QUIET_S = 6.0  # a recording that has not grown for so long has ended
LOOK_S = 2.0
_MAP = re.compile(r"^[a-z0-9_]{1,31}$")


def find_steam(game_dir: pathlib.Path) -> pathlib.Path | None:
    """Steam next to the library that the game is in, or where Windows says it is."""
    for folder in game_dir.resolve().parents:
        if (folder / "steam.exe").is_file():
            return folder / "steam.exe"
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                path = pathlib.Path(str(winreg.QueryValueEx(key, "SteamExe")[0]))
                return path if path.is_file() else None
        except OSError:
            return None
    return None


def _is_running(program: str) -> bool:
    if sys.platform != "win32":
        return False
    out = subprocess.run(
        ["tasklist", "/FI", f"IMAGENAME eq {program}", "/NH"], capture_output=True, text=True, errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False,
    ).stdout  # fmt: skip
    return program.lower() in out.lower()


class Classroom:
    """One lesson at a time. Also takes recordings that the person made without the button."""

    def __init__(
        self, folder: pathlib.Path, game_dir: pathlib.Path, mod: str, maps: Sequence[str], *,
        start: Callable[[list[str]], object] | None = None, playing: Callable[[], bool] | None = None,
    ) -> None:  # fmt: skip
        self.book = WayBook(folder / "ways")
        self.recordings = game_dir / mod
        self.maps = list(maps)
        self._file = folder / "lesson.json"
        self._needs = folder / "needs.json"
        self._steam = find_steam(game_dir)
        self._start = start or (lambda command: subprocess.Popen(command, stdin=subprocess.DEVNULL))
        self._playing = playing or (lambda: _is_running(GAME_PROGRAM))
        self._lock = threading.Lock()
        self._lesson: dict[str, Any] = {"status": "none"}
        self._known = self._all()  # what was there before is left alone
        self._sizes: dict[pathlib.Path, tuple[int, float]] = {}

    def _all(self) -> dict[pathlib.Path, float]:
        return {f: f.stat().st_mtime for f in self.recordings.glob("*.dem")}

    # -- which map -----------------------------------------------------------------------------------------------------

    def next_map(self) -> tuple[str, str]:
        """The map where he needs help most, and what to show him there. Maps that were already shown come last."""
        needs = [n for n in (read_json(self._needs) or {}).get("needs", []) if isinstance(n, dict) and n.get("map") in self.maps]
        listed = [(str(n["map"]), str(n.get("why", ""))[:120]) for n in needs]
        if not listed:
            ladders = {m: Counter(t.word for t in read_things(self.recordings / "maps" / f"{m}.bsp"))["ladder"] for m in self.maps}
            listed = [(m, "It has many ladders.") for m in sorted(self.maps, key=lambda m: -ladders[m])]
        fresh = [n for n in listed if not any(w.who == FRIEND for w in self.book.on(n[0]))]
        return (fresh or listed)[0]

    def task(self, stem: str) -> str:
        there = Counter(t.word for t in read_things(self.recordings / "maps" / f"{stem}.bsp"))
        some = [f"{n} {w}{'s' if n > 1 else ''}" for w, n in there.items() if w in ("ladder", "button", "door", "crate")]
        ladders = " Climb a ladder if you pass one." if there["ladder"] else ""
        return f"Play the normal way, to the next map if you can.{ladders}" + (f" There are {', '.join(some)}." if some else "")

    # -- the lesson ----------------------------------------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        with self._lock:
            if self._lesson["status"] in ("none", "learned", "failed") and self.maps:
                stem, why = self.next_map()
                return {**self._lesson, "next": {"map": stem, "why": why}, "can_teach": self._steam is not None}
            return {**self._lesson, "can_teach": False}

    def begin(self) -> bool:
        with self._lock:
            if self._steam is None or self._lesson["status"] in ("opening", "recording") or not self.maps or self._playing():
                return False
            stem, why = self.next_map()
            if not _MAP.match(stem):
                return False
            name = f"{PREFIX}{time.strftime('%m%d_%H%M%S')}"
            self._lesson = {"status": "opening", "map": stem, "why": why, "task": self.task(stem), "file": f"{name}.dem", "since": time.time()}
            self._start([str(self._steam), "-applaunch", HALF_LIFE, "+map", stem, "+record", name])
            return True

    def look(self) -> None:
        """Call it every few seconds."""
        with self._lock:
            lesson = self._lesson
            if lesson["status"] in ("opening", "recording"):
                self._watch(lesson)
            for path, stamp in self._all().items():
                if self._known.get(path) != stamp and path.name != lesson.get("file") and self._is_quiet(path) and is_finished(path):
                    self._known[path] = stamp
                    self._learn(path)

    def _is_quiet(self, path: pathlib.Path) -> bool:
        size, now = path.stat().st_size, time.monotonic()
        if self._sizes.get(path, (-1, 0.0))[0] != size:
            self._sizes[path] = (size, now)
        return now - self._sizes[path][1] >= QUIET_S

    def _watch(self, lesson: dict[str, Any]) -> None:
        path = self.recordings / lesson["file"]
        playing, waited = self._playing(), time.time() - lesson["since"]
        if not path.is_file():
            if waited > START_S or (waited > 25.0 and not playing):
                self._end("failed", "The game did not record anything. " + (
                    f"Open its console and type: record {path.stem}" if playing else "It was closed again before the map was there."))  # fmt: skip
            return
        lesson["status"] = "recording"
        lesson["seconds"] = round(waited)
        if not self._is_quiet(path) or path.stat().st_size < 4096 and playing:
            return
        if is_finished(path) or not playing:  # a game that was closed hard leaves no list of parts, but the rest can be read
            self._known[path] = path.stat().st_mtime
            self._learn(path)

    def _learn(self, path: pathlib.Path) -> None:
        try:
            parts = read_demo(path)
        except (OSError, ValueError) as exc:
            self._end("failed", f"The recording cannot be read: {exc}")
            return
        ways = ways_of(parts, FRIEND)
        maps = self.book.add(ways)
        if not maps:
            self._end("failed", "The recording is too short to learn from.")
            return
        seconds = round(sum(float(p.moments["ms"].sum()) for p in parts) / 1000.0)
        self._lesson.update(steps=sum(len(w.points) for _, w in ways), maps=maps, seconds=seconds, at=time.time(), recording=str(path))
        self._end("learned", f"He knows your way on {', '.join(maps)} now.")

    def _end(self, status: str, words: str) -> None:
        self._lesson = {**self._lesson, "status": status, "words": words}
        if status == "learned":
            _write_atomic(self._file, self._lesson)

    def keep_looking(self, stop: threading.Event) -> None:
        while not stop.wait(LOOK_S):
            try:
                self.look()
            except OSError:  # the game has the file open, or the folder is gone for a moment
                continue


class Homework:
    """The side of the bot: is there a new lesson, and on which maps?"""

    def __init__(self, folder: pathlib.Path) -> None:
        self._file = folder / "lesson.json"
        self._seen = self._stamp()

    def _stamp(self) -> int:
        return self._file.stat().st_mtime_ns if self._file.is_file() else 0

    def new(self) -> list[str]:
        stamp = self._stamp()
        if stamp == self._seen:
            return []
        self._seen = stamp
        maps = (read_json(self._file) or {}).get("maps", [])
        return [m for m in maps if isinstance(m, str) and _MAP.match(m)] if isinstance(maps, list) else []
