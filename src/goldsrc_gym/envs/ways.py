"""
Rank 4: Ways that a person has shown: where they went on every map, and where they jumped, ducked or pressed use.

They come out of recordings of the original game, and the bot can follow them like somebody who has watched a friend.
Kept on this computer, never in this repository.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import math
import pathlib
import re
import struct
import time

import numpy as np

from goldsrc_gym.envs.demo_file import HEADER_SIZE, DemoPart
from goldsrc_gym.envs.live_run import _write_atomic, read_json
from goldsrc_gym.types import ButtonMask

FRIEND, SOMEBODY = "friend", "somebody"
JUMP, DUCK, USE = 1, 2, 4
POINT_UNITS = 32.0
JUMP_IN_PLACE = 64.0  # units in one tick. More is a loaded game or a teleporter
WAYS_PER_MAP = 6
NEAR_ENOUGH = 700.0  # a way that is further off cannot be found
LOST = 260.0
STUCK_S = 12.0
_NAME = re.compile(r"^[a-z0-9_-]{1,31}$")


@dataclass(slots=True)
class Way:
    who: str
    points: np.ndarray  # float32 (n, 6): x, y, z, yaw, pitch, keys


def ways_of(parts: Sequence[DemoPart], who: str) -> list[tuple[str, Way]]:
    """One way for every time the person was on a map, without the waiting."""
    found = []
    for part in parts:
        m = part.moments
        if not _NAME.match(part.map) or len(m) < 2:
            continue
        far = np.linalg.norm(np.diff(m["origin"].astype(float), axis=0), axis=1)
        for piece in np.split(m, np.flatnonzero(far > JUMP_IN_PLACE) + 1):
            points = _points(piece)
            if len(points) >= 5:
                found.append((part.map, Way(who, points)))
    return found


def _points(m: np.ndarray) -> np.ndarray:
    rows: list[tuple[float, ...]] = []
    last, keys, held = None, 0, True
    for tick in m:
        here = tick["origin"].astype(float)
        buttons = int(tick["buttons"])
        use = bool(buttons & ButtonMask.USE)
        keys |= JUMP * bool(buttons & ButtonMask.JUMP) | DUCK * bool(tick["eye"] < 20.0)
        pressed, held = use and not held, use
        if last is None or pressed or np.linalg.norm(here - last) >= POINT_UNITS:
            rows.append((*here, float(tick["yaw"]), float(tick["pitch"]), keys | USE * pressed))
            last, keys = here, 0
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def is_finished(path: pathlib.Path) -> bool:
    """The game writes the list of parts last, so a recording without one is still running."""
    with path.open("rb") as file:
        head = file.read(HEADER_SIZE)
    return len(head) == HEADER_SIZE and head.startswith(b"HLDEMO\0") and struct.unpack_from("<i", head, HEADER_SIZE - 4)[0] > 0


class WayBook:
    """All ways he was shown, one small file per map."""

    def __init__(self, folder: pathlib.Path) -> None:
        self.folder = folder
        self._cache: dict[str, tuple[int, list[Way]]] = {}

    def _file(self, stem: str) -> pathlib.Path:
        return self.folder / f"{stem}.json"

    def on(self, stem: str) -> list[Way]:
        """The ways on one map. A friend comes first, and the newest before older ones."""
        path = self._file(stem)
        if not _NAME.match(stem) or not path.is_file():
            return []
        stamp = path.stat().st_mtime_ns
        if stem not in self._cache or self._cache[stem][0] != stamp:
            self._cache[stem] = (stamp, self._load(path))
        return self._cache[stem][1]

    @staticmethod
    def _load(path: pathlib.Path) -> list[Way]:
        ways = []
        for item in (read_json(path) or {}).get("ways", []):
            try:
                points = np.array(item["points"], dtype=np.float32).reshape(-1, 6)
                if len(points) >= 5 and np.isfinite(points).all():
                    ways.append(Way(FRIEND if item["who"] == FRIEND else SOMEBODY, points))
            except (KeyError, TypeError, ValueError):
                continue
        return sorted(ways, key=lambda w: w.who != FRIEND)

    def add(self, ways: Sequence[tuple[str, Way]]) -> list[str]:
        """Returns the maps in the order in which they were shown."""
        self.folder.mkdir(parents=True, exist_ok=True)
        maps = list(dict.fromkeys(stem for stem, _ in ways))
        for stem in maps:
            new = [w for s, w in ways if s == stem][::-1]
            kept = sorted([*new, *self.on(stem)], key=lambda w: w.who != FRIEND)[:WAYS_PER_MAP]
            shown = [{"who": w.who, "points": [[round(float(v), 1) for v in p] for p in w.points]} for w in kept]
            _write_atomic(self._file(stem), {"updated": time.time(), "ways": shown})
        return maps


@dataclass(slots=True)
class Step:
    """Where to go next on a way."""

    who: str
    at: tuple[float, float, float]
    keys: int  # what the person pressed around here
    left: float  # units until the end of the way


class Follower:
    """Finds the way on a map and keeps the place on it. Time is game time."""

    def __init__(self, book: WayBook) -> None:
        self.book = book
        self.stem = ""
        self.way: Way | None = None
        self.index = 0
        self._since = 0.0
        self._done: set[int] = set()
        self._wait_until = 0.0
        self.ended = ""  # why the last way was left: the end, or stuck

    def forget(self) -> None:
        self.stem, self.way, self.index = "", None, 0
        self._done, self._wait_until = set(), 0.0

    def _find(self, ways: list[Way], here: np.ndarray, clock: float) -> bool:
        best = None
        for k, way in enumerate(ways):
            if id(way) in self._done:
                continue
            d = np.linalg.norm((way.points[:-2, :3] - here) * (1.0, 1.0, 2.0), axis=1)
            near = float(d.min())
            if near < NEAR_ENOUGH and (best is None or (way.who != FRIEND, near + 40.0 * k) < best[0]):
                # Where a way crosses itself, begin with the earlier part
                best = ((way.who != FRIEND, near + 40.0 * k), way, int(np.flatnonzero(d <= near + 48.0)[0]))
        if best is None:
            return False
        self.way, self.index, self._since = best[1], best[2], clock
        return True

    def step(
        self, stem: str, here: np.ndarray, clock: float, sees: Callable[[np.ndarray], np.ndarray], *, pressed_use: bool
    ) -> Step | None:
        """`sees` tells which of some points the eyes reach right now."""
        if stem != self.stem:
            self.forget()
            self.stem = stem
        ways = self.book.on(stem)
        if clock < self._wait_until or not ways:
            return None
        if self.way is None and not self._find(ways, here, clock):
            self._wait_until = clock + 2.0
            return None
        assert self.way is not None
        points = self.way.points
        d = np.linalg.norm(points[self.index : self.index + 60, :3] - here, axis=1)
        # Never run past a place where the person pressed use before it is done here too
        uses = np.flatnonzero(points[self.index : self.index + 60, 5].astype(int) & USE)
        gate = int(uses[0]) if len(uses) else None
        if gate is not None and pressed_use and d[gate] < 72.0:
            self.index, self._since, gate = self.index + gate + 1, clock, None
            d = np.linalg.norm(points[self.index : self.index + 60, :3] - here, axis=1)
        if self.index >= len(points) - 2:
            self._done.add(id(self.way))
            self.way, self.ended = None, "the end"
            return None
        reachable = d if gate is None else d[: gate + 1]
        nearest = int(np.argmin(reachable))
        if nearest > 0 and reachable[nearest] < 96.0:
            self.index, self._since = self.index + nearest, clock
            gate = None if gate is None else gate - nearest
        elif clock - self._since > STUCK_S or reachable.min() > LOST:
            if clock - self._since > STUCK_S and gate == 0:
                self.index += 1  # pressing use does nothing here, so go on without it
                self._since = clock
            else:
                self.way, self.ended = None, "stuck"
                self._wait_until = clock + (4.0 if clock - self._since > STUCK_S else 0.5)
                return None
        return self._ahead(points, here, sees, gate)

    def _ahead(self, points: np.ndarray, here: np.ndarray, sees: Callable[[np.ndarray], np.ndarray], gate: int | None) -> Step:
        assert self.way is not None
        rest = points[self.index :]
        left = float(np.linalg.norm(np.diff(rest[:, :3], axis=0), axis=1).sum())
        keys = int(np.bitwise_or.reduce(rest[:4, 5].astype(int))) & ~USE
        if gate == 0 or (gate is not None and np.linalg.norm(rest[gate, :3] - here) < 56.0):
            # Stand here and look where the person looked when they pressed use
            x, y, z, yaw, pitch, _ = (float(v) for v in rest[gate])
            a, b = math.radians(yaw), math.radians(-pitch)
            at = (x + 64.0 * math.cos(a) * math.cos(b), y + 64.0 * math.sin(a) * math.cos(b), z + 28.0 + 64.0 * math.sin(b))
            return Step(self.way.who, at, keys | USE, left)
        some = rest[1 : 11 if gate is None else gate + 1, :3].astype(float)
        far = np.linalg.norm(some - here, axis=1)
        seen = np.flatnonzero(sees(some + (0.0, 0.0, 20.0)) & (far > 40.0))
        pick = int(seen[-1]) if len(seen) else min(int(np.searchsorted(np.maximum.accumulate(far), 72.0)), len(some) - 1)
        x, y, z = (float(v) for v in some[pick])
        return Step(self.way.who, (x, y, z + 28.0), keys, left)
