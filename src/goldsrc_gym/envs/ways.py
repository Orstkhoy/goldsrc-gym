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
CLIMB = 8  # only in a `Step`, found out from the ladders of the map
POINT_UNITS = 32.0
JUMP_IN_PLACE = 64.0  # units in one tick. More is a loaded game or a teleporter
WAYS_PER_MAP = 6
NEAR_ENOUGH = 700.0  # a way that is further off cannot be found
LOST = 260.0
STUCK_S = 12.0
FELL_S = 0.6  # so long he has to be nearer to an earlier point, until he goes on from there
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
        self._on_course = 0.0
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
        self.way, self.index, self._since, self._on_course = best[1], best[2], clock, clock
        return True

    def step(
        self, stem: str, here: np.ndarray, clock: float, sees: Callable[[np.ndarray], np.ndarray], *, pressed_use: bool,
        ladders: Sequence[tuple[Sequence[float], Sequence[float]]] = (),
    ) -> Step | None:  # fmt: skip
        """`sees` tells which of some points the eyes reach right now. `ladders` are the lowest and highest corners of each."""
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
        self._start_again_after_a_fall(points, here, clock)
        d = np.linalg.norm(points[self.index : self.index + 60, :3] - here, axis=1)
        # Never run past a place where the person pressed use before it is done here too
        uses = np.flatnonzero(points[self.index : self.index + 60, 5].astype(int) & USE)
        gate = int(uses[0]) if len(uses) else None
        if gate is not None and pressed_use and d[gate] < 72.0:
            self.index, self._since, gate = self.index + gate + 1, clock, None
            d = np.linalg.norm(points[self.index : self.index + 60, :3] - here, axis=1)
        if self.index >= len(points) - 2:
            return self._arrived()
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
        if self.index >= len(points) - 1:
            return self._arrived()
        return self._ahead(points, here, sees, gate, ladders)

    def _start_again_after_a_fall(self, points: np.ndarray, here: np.ndarray, clock: float) -> None:
        """Off a ladder, for example. Then the next point hangs in the air, and an earlier one is right here."""
        before = np.linalg.norm(points[max(0, self.index - 40) : self.index + 1, :3] - here, axis=1)
        back = len(before) - 1 - int(before.argmin())
        if back < 2 or before.min() > 56.0 or before[-1] < 72.0:
            self._on_course = clock
        elif clock - self._on_course > FELL_S:
            self.index, self._on_course = self.index - back, clock

    def _arrived(self) -> None:
        self._done.add(id(self.way))
        self.way, self.ended = None, "the end"

    def _ahead(
        self, points: np.ndarray, here: np.ndarray, sees: Callable[[np.ndarray], np.ndarray], gate: int | None,
        ladders: Sequence[tuple[Sequence[float], Sequence[float]]],
    ) -> Step:  # fmt: skip
        assert self.way is not None
        rest = points[self.index :]
        left = float(np.linalg.norm(np.diff(rest[:, :3], axis=0), axis=1).sum())
        # A jump has to be where the person jumped. To duck a bit earlier does no harm
        keys = int(np.bitwise_or.reduce(rest[:2, 5].astype(int))) & JUMP | int(np.bitwise_or.reduce(rest[:4, 5].astype(int))) & DUCK
        if gate == 0 or (gate is not None and np.linalg.norm(rest[gate, :3] - here) < 56.0):
            # Stand here and look where the person looked when they pressed use
            x, y, z, yaw, pitch, _ = (float(v) for v in rest[gate])
            a, b = math.radians(yaw), math.radians(-pitch)
            at = (x + 64.0 * math.cos(a) * math.cos(b), y + 64.0 * math.sin(a) * math.cos(b), z + 28.0 + 64.0 * math.sin(b))
            return Step(self.way.who, at, keys | USE, left)
        last = 11 if gate is None else gate + 1
        climb = _first_climb(rest[:last].astype(float), ladders)
        if climb is not None:
            foot = rest[climb].astype(float)
            if math.dist(foot[:2], here[:2]) < 40.0:
                return self._on_ladder(rest[climb : climb + 2].astype(float), here, left)
            last = climb + 1  # to the ladder first, not to what is above it
        some = rest[min(1, last - 1) : last, :3].astype(float)
        far = np.linalg.norm(some - here, axis=1)
        seen = np.flatnonzero(sees(some + (0.0, 0.0, 20.0)) & (far > 40.0))
        pick = int(seen[-1]) if len(seen) else min(int(np.searchsorted(np.maximum.accumulate(far), 72.0)), len(some) - 1)
        x, y, z = (float(v) for v in some[pick])
        return Step(self.way.who, (x, y, z + 28.0), keys, left)

    def _on_ladder(self, piece: np.ndarray, here: np.ndarray, left: float) -> Step:
        """Everything above is straight overhead, so face the way the person faced, look up or down, and walk into it."""
        assert self.way is not None
        yaw, pitch = math.radians(piece[0, 3]), piece[0, 4]
        x, y = piece[1, 0] + 48.0 * math.cos(yaw), piece[1, 1] + 48.0 * math.sin(yaw)
        up = min(max(-pitch, 30.0), 70.0) if piece[1, 2] > piece[0, 2] else -min(max(pitch, 50.0), 70.0)
        z = here[2] + 28.0 + math.dist((x, y), here[:2]) * math.tan(math.radians(up))
        return Step(self.way.who, (float(x), float(y), float(z)), CLIMB, left)


def _first_climb(piece: np.ndarray, ladders: Sequence[tuple[Sequence[float], Sequence[float]]]) -> int | None:
    """Where the way goes up or down a ladder for the first time. Lifts and falls do not count."""
    d = np.abs(np.diff(piece[:, :3], axis=0))
    for k in np.flatnonzero((d[:, 2] >= 12.0) & (d[:, 2] > 1.2 * np.hypot(d[:, 0], d[:, 1]))):
        middle = (piece[k, :3] + piece[k + 1, :3]) / 2.0
        if any(np.linalg.norm(np.clip(middle, lo, hi) - middle) < 48.0 for lo, hi in ladders):
            return int(k)
    return None
