"""
Rank 4: Ways that a person has shown: where they went on every map, and where they jumped, ducked, pressed use or hit something.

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
JUMP, DUCK, USE, HIT = 1, 2, 4, 8
CLIMB = 16  # only in a `Step`, found out from the ladders of the map
POINT_UNITS = 32.0
JUMP_IN_PLACE = 64.0  # units in one tick. More is a loaded game or a teleporter
WAYS_PER_MAP = 6
NEAR_ENOUGH = 700.0  # a way that is further off cannot be found
LOST = 260.0
MIN_FALL = 6  # points
AVOID_S, AVOID = 60.0, 160.0  # after he got stuck: how long, and how far around the point he could not reach
LONG_JUMP_SPEED = 420.0  # nobody runs that fast
BESIDE = 128.0  # so far to the side he is still on the way
STUCK_S = 12.0
HOP_S = 2.5  # something is in the way, so he tries to hop over it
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
            found += [(part.map, Way(who, points)) for points in _without_falls(_points(piece)) if len(points) >= 5]
    return found


def _points(m: np.ndarray) -> np.ndarray:
    rows: list[tuple[float, ...]] = []
    last, keys, held, hitting = None, 0, True, False
    jumping = (m["buttons"] & int(ButtonMask.JUMP)) > 0
    takes_off = np.zeros(len(m), dtype=bool)  # the last moment on the ground, because a jump over a gap has to be exact
    takes_off[:-1] = (m["ground"][:-1] > 0) & (m["ground"][1:] == 0) & (jumping[:-1] | jumping[1:])
    # With the long jump module, a jump while crouching flies much further. So a normal one must not begin with a crouch
    speed = np.hypot(m["velocity"][:, 0], m["velocity"][:, 1])
    far = np.zeros(len(m), dtype=bool)
    far[:-1] = speed[1:] > LONG_JUMP_SPEED
    for tick, leaves, long_jump in zip(m, takes_off, far):
        here = tick["origin"].astype(float)
        buttons = int(tick["buttons"])
        use = bool(buttons & ButtonMask.USE)
        keys |= JUMP * bool(leaves or (buttons & ButtonMask.JUMP and tick["water"] > 0)) | DUCK * bool(tick["eye"] < 20.0)
        pressed, held = use and not held, use
        hit = bool(buttons & ButtonMask.ATTACK1)
        keys |= HIT * hit
        swings, hitting = hit and not hitting, hit
        if last is None or pressed or swings or leaves or np.linalg.norm(here - last) >= POINT_UNITS:
            if leaves:
                keys = keys & ~DUCK | DUCK * bool(long_jump)
            rows.append((*here, float(tick["yaw"]), float(tick["pitch"]), keys | USE * pressed))
            last, keys = here, 0
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def _without_falls(points: np.ndarray) -> list[np.ndarray]:
    """
    The way without the times when the person fell down and climbed back to where they had been, and before it every such time
    as a way of its own. So the bot knows how to get out of a gap, but does not jump into it because the person did.
    """
    falls, k = [], 0
    while k < len(points) - MIN_FALL:
        back = np.flatnonzero(np.linalg.norm(points[k + MIN_FALL :, :3] - points[k, :3], axis=1) < 56.0)
        for last in (k + MIN_FALL + int(b) for b in back[::-1]):
            inside = points[k + 1 : last]
            if inside[:, 2].min() < points[k, 2] - 72.0 and not (inside[:, 5].astype(int) & (USE | HIT)).any():
                falls.append(points[k : last + 1])
                points = np.concatenate([points[: k + 1], points[last:]])
                break
        k += 1
    return [*falls, points]  # the book puts the last one first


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
        self._been_at: set[int] = set()  # items
        self._done: set[int] = set()
        self._stuck_at: list[tuple[float, np.ndarray]] = []
        self._wait_until = 0.0
        self.ended = ""  # why the last way was left: the end, or stuck

    def forget(self) -> None:
        self.stem, self.way, self.index = "", None, 0
        self._done, self._stuck_at, self._wait_until = set(), [], 0.0
        self._been_at: set[int] = set()

    def _find(self, ways: list[Way], here: np.ndarray, clock: float) -> bool:
        best = None
        self._stuck_at = [(until, place) for until, place in self._stuck_at if clock < until]
        for k, way in enumerate(ways):
            if id(way) in self._done:
                continue
            d = np.linalg.norm((way.points[:-2, :3] - here) * (1.0, 1.0, 2.0), axis=1)
            d[self._avoided(way.points[:-2])] = np.inf
            near = float(d.min())
            if near < NEAR_ENOUGH and (best is None or (way.who != FRIEND, near + 40.0 * k) < best[0]):
                # Where a way crosses itself, begin with the earlier part
                best = ((way.who != FRIEND, near + 40.0 * k), way, int(np.flatnonzero(d <= near + 48.0)[0]))
        if best is None:
            return False
        self.way, self.index, self._since, self._on_course = best[1], best[2], clock, clock
        return True

    def _avoided(self, points: np.ndarray) -> np.ndarray:
        """Which points are close to one that he could not reach a moment ago. There may be a wall between him and them."""
        no = np.zeros(len(points), dtype=bool)
        for _, place in self._stuck_at:
            no |= np.linalg.norm(points[:, :3] - place, axis=1) < AVOID
        return no

    def step(
        self, stem: str, here: np.ndarray, clock: float, sees: Callable[[np.ndarray], np.ndarray], *, pressed_use: bool,
        ladders: Sequence[tuple[Sequence[float], Sequence[float]]] = (), items: Sequence[Sequence[float]] = (),
        in_air: bool = False, in_water: bool = False,
    ) -> Step | None:  # fmt: skip
        """
        `sees` tells which of some points the eyes reach right now. `ladders` are the lowest and highest corners of each,
        and `items` the places of things that can be picked up.
        """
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
        if self._start_again_after_a_fall(points, here, clock, ways):
            points = self.way.points
        d = np.linalg.norm(points[self.index : self.index + 60, :3] - here, axis=1)
        # Never run past a place where the person pressed use before it is done here too
        uses = np.flatnonzero(points[self.index : self.index + 60, 5].astype(int) & USE)
        gate = int(uses[0]) if len(uses) else None
        if gate is not None and pressed_use and d[gate] < 72.0:
            self.index, self._since, gate = self.index + gate + 1, clock, None
            d = np.linalg.norm(points[self.index : self.index + 60, :3] - here, axis=1)
        if self.index >= len(points) - 2:
            return self._arrived()
        reachable = np.where(self._avoided(points[self.index : self.index + 60]), np.inf, d)
        if gate is not None:
            reachable = reachable[: gate + 1]
        item = self._item_ahead(points, here, items)
        if item is not None and item[0] < len(reachable):
            reachable = reachable[: item[0] + 1]
        else:
            item = None
        nearest = int(np.argmin(reachable))
        if nearest > 0 and reachable[nearest] < BESIDE:
            self.index, self._since = self.index + nearest, clock
            gate = None if gate is None else gate - nearest
            item = None if item is None else (item[0] - nearest, item[1])
        elif clock - self._since > STUCK_S or reachable.min() > LOST:
            if clock - self._since > STUCK_S and item is not None:
                self._been_at.add(item[1])  # it is gone, or it cannot be reached
                self._since = clock
            elif clock - self._since > STUCK_S and gate == 0:
                self.index += 1  # pressing use does nothing here, so go on without it
                self._since = clock
            else:
                if clock - self._since > STUCK_S:
                    self._stuck_at.append((clock + AVOID_S, points[self.index, :3].astype(float)))
                self.way, self.ended = None, "stuck"
                self._wait_until = clock + (4.0 if clock - self._since > STUCK_S else 0.5)
                return None
        if self.index >= len(points) - 1:
            return self._arrived()
        if item is not None and item[0] <= 2:
            x, y, _ = items[item[1]]
            left = float(np.linalg.norm(np.diff(points[self.index :, :3], axis=0), axis=1).sum())
            return Step(self.way.who, (float(x), float(y), float(here[2]) + 28.0), 0, left)
        step = self._ahead(points, here, sees, gate, ladders, clock)
        if in_air or in_water:
            step.keys = self._keys_off_the_ground(step.keys, in_water)
        return step

    def _keys_off_the_ground(self, keys: int, in_water: bool) -> int:
        """In the air there is nothing to jump from, but crouching lifts the feet onto the edge. In water, both keys swim."""
        assert self.way is not None
        now = int(np.bitwise_or.reduce(self.way.points[self.index : self.index + (2 if in_water else 4), 5].astype(int)))
        return keys & ~(JUMP | DUCK) | now & (JUMP | DUCK if in_water else DUCK)

    def _take_off(self, points: np.ndarray, here: np.ndarray) -> int:
        """The keys for the jump, if this is the spot where the person jumped. One decision moves him by 26 units, so the last one before it counts."""
        for k in range(max(0, self.index - 1), min(self.index + 4, len(points) - 1)):
            if int(points[k, 5]) & JUMP:
                ahead = points[k + 1, :2] - points[k, :2]
                left = float(np.dot(points[k, :2] - here[:2], ahead)) / max(float(np.linalg.norm(ahead)), 1e-6)
                if -40.0 < left < 12.0:
                    return int(points[k, 5]) & (JUMP | DUCK)
        return 0

    def _item_ahead(self, points: np.ndarray, here: np.ndarray, items: Sequence[Sequence[float]]) -> tuple[int, int] | None:
        """The next thing that the person walked over, for example a crowbar. Without it, the rest of the way may be closed."""
        best = None
        for k, item in enumerate(items):
            off = points[self.index : self.index + 60, :3] - np.asarray(item, dtype=float)
            if math.dist(here[:2], item[:2]) < 30.0 and abs(here[2] - item[2]) < 72.0:
                self._been_at.add(k)
            if k in self._been_at:
                continue
            near = np.flatnonzero((np.hypot(off[:, 0], off[:, 1]) < 48.0) & (np.abs(off[:, 2]) < 60.0))
            if len(near) and (best is None or near[0] < best[0]):
                best = (int(near[0]), k)
        return best

    def _start_again_after_a_fall(self, points: np.ndarray, here: np.ndarray, clock: float, ways: list[Way]) -> bool:
        """Then the next point hangs in the air. Go on from an earlier one, or on a way that the person took down here."""
        before = np.linalg.norm(points[max(0, self.index - 40) : self.index + 1, :3] - here, axis=1)
        back = len(before) - 1 - int(before.argmin())
        off_the_ladder = back >= 2 and before.min() <= 56.0 and before[-1] >= 72.0
        if not off_the_ladder and points[self.index, 2] - here[2] < 72.0:
            self._on_course = clock
        elif clock - self._on_course > FELL_S:
            self._on_course = clock
            if off_the_ladder:
                self.index -= back
                return False
            near = [np.linalg.norm((w.points[:-2, :3] - here) * (1.0, 1.0, 5.0), axis=1) for w in ways]
            best = min(range(len(ways)), key=lambda k: float(near[k].min()))
            if near[best].min() < 400.0:
                self.way, self.index, self._since = ways[best], int(near[best].argmin()), clock
                return True
        return False

    def _arrived(self) -> None:
        self._done.add(id(self.way))
        self.way, self.ended = None, "the end"

    def _ahead(
        self, points: np.ndarray, here: np.ndarray, sees: Callable[[np.ndarray], np.ndarray], gate: int | None,
        ladders: Sequence[tuple[Sequence[float], Sequence[float]]], clock: float,
    ) -> Step:  # fmt: skip
        assert self.way is not None
        rest = points[self.index :]
        left = float(np.linalg.norm(np.diff(rest[:, :3], axis=0), axis=1).sum())
        # They duck in the air, to get their feet over the edge. On the ground before it, he would only lose speed
        now, soon = (int(np.bitwise_or.reduce(rest[:n, 5].astype(int))) for n in (2, 4))
        takes_off = self._take_off(points, here)
        keys = takes_off if takes_off else 0 if soon & JUMP else now & DUCK
        if clock - self._since > HOP_S:
            keys |= JUMP
        if gate == 0 or (gate is not None and np.linalg.norm(rest[gate, :3] - here) < 56.0):
            # Stand here and look where the person looked when they pressed use
            return Step(self.way.who, _in_view(rest[gate], 64.0), keys | USE, left)
        swings = np.flatnonzero(rest[: 4 if gate is None else gate + 1, 5].astype(int) & HIT)
        if len(swings) and np.linalg.norm(rest[swings[0], :3] - here) < 80.0:
            # Walk into it and look where the person looked, until it breaks and the way is free
            return Step(self.way.who, _in_view(rest[swings[0]], 96.0), keys | HIT, left)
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


def _in_view(point: np.ndarray, far: float) -> tuple[float, float, float]:
    """What the person had in front of their eyes there."""
    x, y, z, yaw, pitch, _ = (float(v) for v in point)
    a, b = math.radians(yaw), math.radians(-pitch)
    return (x + far * math.cos(a) * math.cos(b), y + far * math.sin(a) * math.cos(b), z + 28.0 + far * math.sin(b))


def _first_climb(piece: np.ndarray, ladders: Sequence[tuple[Sequence[float], Sequence[float]]]) -> int | None:
    """Where the way goes up or down a ladder for the first time. Lifts and falls do not count."""
    d = np.abs(np.diff(piece[:, :3], axis=0))
    for k in np.flatnonzero((d[:, 2] >= 12.0) & (d[:, 2] > 1.2 * np.hypot(d[:, 0], d[:, 1]))):
        middle = (piece[k, :3] + piece[k + 1, :3]) / 2.0
        if any(np.linalg.norm(np.clip(middle, lo, hi) - middle) < 48.0 for lo, hi in ladders):
            return int(k)
    return None
