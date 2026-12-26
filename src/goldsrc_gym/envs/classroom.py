"""
Rank 4: Lessons from a person. Opens GoldSrc Reborn on a map where the bot needs help, lets the game record what the
person does, and turns the recording into ways as soon as they close it.

Also takes recordings of the original game that somebody puts into its folder. Nothing in that folder is changed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
import pathlib
import re
import subprocess
import threading
import time
from typing import Any

from goldsrc_gym.envs.demo_file import DemoPart, read_demo
from goldsrc_gym.envs.live_run import _write_atomic, read_json
from goldsrc_gym.envs.map_things import read_things
from goldsrc_gym.envs.play_file import read_play
from goldsrc_gym.envs.ways import FRIEND, WayBook, is_finished, ways_of

QUIET_S = 6.0  # a recording that has not grown for so long has ended
LOOK_S = 2.0
_MAP = re.compile(r"^[a-z0-9_]{1,31}$")


class Classroom:
    """One lesson at a time. Also takes recordings that the person made without the button."""

    def __init__(
        self, folder: pathlib.Path, game_dir: pathlib.Path, mod: str, maps: Sequence[str], *,
        game_bin: pathlib.Path | None = None, start: Callable[[list[str]], Any] | None = None,
    ) -> None:  # fmt: skip
        self.book = WayBook(folder / "ways")
        self.recordings = game_dir / mod
        self.lessons = folder / "lessons"
        self.maps = list(maps)
        self.game_bin = game_bin
        self._base, self._mod = game_dir, mod
        self._file = folder / "lesson.json"
        self._needs = folder / "needs.json"
        self._start = start or self._open
        self._game: Any = None
        self._lock = threading.Lock()
        self._lesson: dict[str, Any] = {"status": "none"}
        self._known = self._all()  # what was there before is left alone
        self._sizes: dict[pathlib.Path, tuple[int, float]] = {}

    def _open(self, command: list[str]) -> subprocess.Popen[bytes]:
        quiet = subprocess.DEVNULL
        return subprocess.Popen(command, cwd=str(pathlib.Path(command[0]).parent), stdin=quiet, stdout=quiet, stderr=quiet)

    def _playing(self) -> bool:
        return self._game is not None and self._game.poll() is None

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
                return {**self._lesson, "next": {"map": stem, "why": why}, "again": self._last_map(), "can_teach": self.game_bin is not None}
            return {**self._lesson, "can_teach": False}

    def _last_map(self) -> str | None:
        """Where the last lesson really began. Somebody can also change the map in the console of the game."""
        maps = (read_json(self._file) or {}).get("maps")
        return maps[0] if isinstance(maps, list) and maps and maps[0] in self.maps else None

    def begin(self, *, again: bool = False) -> bool:
        """The next map, or once more the one of the last lesson, for example to show the way out of a gap."""
        with self._lock:
            if self.game_bin is None or self._lesson["status"] == "recording" or not self.maps or self._playing():
                return False
            stem, why = (self._last_map() or "", "Once more.") if again else self.next_map()
            if not _MAP.match(stem):
                return False
            self.lessons.mkdir(parents=True, exist_ok=True)
            file = self.lessons / f"{time.strftime('%Y%m%d_%H%M%S')}.gsrplay"
            level = self.recordings / "maps" / f"{stem}.bsp"
            self._lesson = {"status": "recording", "map": stem, "why": why, "task": self.task(stem), "file": file.name, "since": time.time()}
            try:
                self._game = self._start([str(self.game_bin), f"--base={self._base}", f"--game={self._mod}", f"--map={level}", f"--record={file}"])
            except OSError as exc:
                self._end("failed", f"GoldSrc Reborn did not open: {exc.strerror}")
                return False
            return True

    def look(self) -> None:
        """Call it every few seconds."""
        with self._lock:
            lesson = self._lesson
            if lesson["status"] == "recording":
                self._watch(lesson)
            for path, stamp in self._all().items():
                if self._known.get(path) != stamp and self._is_quiet(path) and is_finished(path):
                    self._known[path] = stamp
                    self._learn(path, read_demo)

    def _is_quiet(self, path: pathlib.Path) -> bool:
        size, now = path.stat().st_size, time.monotonic()
        if self._sizes.get(path, (-1, 0.0))[0] != size:
            self._sizes[path] = (size, now)
        return now - self._sizes[path][1] >= QUIET_S

    def _watch(self, lesson: dict[str, Any]) -> None:
        lesson["seconds"] = round(time.time() - lesson["since"])
        if self._playing():
            return
        path = self.lessons / lesson["file"]
        if path.is_file():
            self._learn(path, read_play)
        else:
            self._end("failed", "GoldSrc Reborn closed again before it could record.")

    def _learn(self, path: pathlib.Path, read: Callable[[pathlib.Path], list[DemoPart]]) -> None:
        try:
            parts = read(path)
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
