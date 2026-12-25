"""
Rank 4: Remembers how every map looks, as far as the bots have seen it. Kept on disk between sessions.

Hunts and trainings write it, and the control panel shows it. Plans only ever grow, so programs that
save the same map at the same time are merged instead of overwriting each other.
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
from dataclasses import dataclass, field
import json
import os
import pathlib
import re
import time
from typing import Any

import numpy as np

WALL_UNITS = 16
PLACE_UNITS = 32
FLOOR_UNITS = 160.0
WALL_RANGE = 1200.0
FOV_X_DEG = 90.0
FOV_Y_DEG = 60.0
MAX_SLOPE_DEG = 2.0  # steeper rays hit the floor or the ceiling before a wall
SAVE_EVERY_S = 10.0
LOCK_WAIT_S = 5.0
LOCK_STALE_S = 30.0  # left behind by a program that was killed while saving
_NAME = re.compile(r"^[a-z0-9_-]{1,31}$")

Cell = tuple[int, int, int]  # x, y, floor


def default_atlas_dir() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym" / "maps"


@dataclass(slots=True)
class _Plan:
    walls: set[Cell] = field(default_factory=set)
    visited: set[Cell] = field(default_factory=set)
    updated: float = 0.0
    changed: bool = False


class Atlas:
    """One floor plan per map, drawn from what the bots see at eye height."""

    def __init__(self, folder: pathlib.Path | None = None) -> None:
        self.folder = folder or default_atlas_dir()
        self._plans: dict[str, _Plan] = {}
        self._loaded: dict[str, tuple[int, int]] = {}
        self._last_save = time.monotonic()
        self.refresh()

    def refresh(self) -> None:
        """Take over what other programs have saved."""
        for path in self.folder.glob("*.json"):
            self._load(path)

    @staticmethod
    def _stamp(path: pathlib.Path) -> tuple[int, int]:
        info = path.stat()
        return info.st_mtime_ns, info.st_size

    def _load(self, path: pathlib.Path, *, always: bool = False) -> None:
        try:
            stamp = self._stamp(path)
            if not always and self._loaded.get(path.stem) == stamp:
                return
            data = json.loads(path.read_text(encoding="utf-8"))
            cells = {k: {(x, y, z) for x, y, z in zip(*[iter(data[k])] * 3)} for k in ("walls", "visited")}
            updated = float(data["updated"])
        except (OSError, ValueError, KeyError, TypeError):
            return  # a damaged or busy file only costs one map for now
        plan = self._plans.setdefault(path.stem, _Plan())
        plan.walls |= cells["walls"]
        plan.visited |= cells["visited"]
        plan.updated = max(plan.updated, updated)
        self._loaded[path.stem] = stamp

    def extend(
        self, stem: str, origin: tuple[float, float, float], yaw: float, pitch: float, depth: np.ndarray, kind: np.ndarray
    ) -> None:
        """Add one view. `depth` is in units, `kind` 1 is the world itself."""
        stem = stem.lower()
        x, y, z = origin
        if not _NAME.match(stem) or not np.all(np.isfinite([x, y, z, yaw, pitch])):
            return
        plan = self._plans.setdefault(stem, _Plan())
        before = len(plan.walls) + len(plan.visited)
        floor = int(z // FLOOR_UNITS)
        plan.visited.add((int(x // PLACE_UNITS), int(y // PLACE_UNITS), floor))
        # Use the row that looks level, whatever way the player looks. Positive pitch looks down, row 0 is the top.
        rows = depth.shape[0]
        slopes = -pitch - ((np.arange(rows) + 0.5) / rows - 0.5) * FOV_Y_DEG
        row = int(np.argmin(np.abs(slopes)))
        if abs(slopes[row]) <= MAX_SLOPE_DEG:
            columns = np.arange(depth.shape[1])
            angle = np.radians(yaw + FOV_X_DEG * (0.5 - (columns + 0.5) / depth.shape[1]))
            hit = (kind[row] == 1) & (depth[row] < WALL_RANGE)
            wx = np.floor((x + np.cos(angle) * depth[row])[hit] / WALL_UNITS).astype(int)
            wy = np.floor((y + np.sin(angle) * depth[row])[hit] / WALL_UNITS).astype(int)
            plan.walls.update((a, b, floor) for a, b in zip(wx.tolist(), wy.tolist()))
        if len(plan.walls) + len(plan.visited) != before:
            plan.changed, plan.updated = True, time.time()

    @contextlib.contextmanager
    def _only_one_saves(self) -> Iterator[bool]:
        """Another program must not save between our reading and our writing. Yields False if it is not our turn."""
        lock = self.folder / ".lock"
        deadline = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except (FileExistsError, PermissionError):  # Windows also refuses while it is being deleted
                with contextlib.suppress(OSError):
                    if time.time() - lock.stat().st_mtime > LOCK_STALE_S:
                        lock.unlink(missing_ok=True)
                        continue
                if time.monotonic() > deadline:
                    yield False
                    return
                time.sleep(0.005)
        try:
            yield True
        finally:
            os.close(handle)
            lock.unlink(missing_ok=True)

    def save(self, *, force: bool = False) -> None:
        if not force and time.monotonic() - self._last_save < SAVE_EVERY_S:
            return
        self._last_save = time.monotonic()
        if not any(plan.changed for plan in self._plans.values()):
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        with self._only_one_saves() as our_turn:
            if our_turn:
                self._save_changed()

    def _save_changed(self) -> None:
        for stem, plan in self._plans.items():
            if not plan.changed:
                continue
            path = self.folder / f"{stem}.json"
            # Always read again: two quick saves can carry the same time, and then the other one would be lost
            self._load(path, always=True)
            tmp = self.folder / f"{stem}.{os.getpid()}.tmp"
            tmp.write_text(json.dumps(self.plan(stem) | {"updated": plan.updated}), encoding="utf-8")
            for _ in range(50):
                try:
                    os.replace(tmp, path)
                    self._loaded[stem] = self._stamp(path)
                    plan.changed = False
                    break
                except PermissionError:  # Windows: being read right now
                    time.sleep(0.01)
            tmp.unlink(missing_ok=True)

    def plan(self, stem: str) -> dict[str, Any]:
        plan = self._plans.get(stem, _Plan())
        return {"walls": [c for cell in plan.walls for c in cell], "visited": [c for cell in plan.visited for c in cell]}

    def listing(self) -> list[dict[str, Any]]:
        return [
            {"map": stem, "places": len(p.visited), "updated": round(p.updated)} for stem, p in sorted(self._plans.items())
        ]
