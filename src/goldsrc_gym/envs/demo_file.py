"""
Rank 4: Reads what a person did out of a demo file of the original game.

A `.dem` file holds, for every picture, where the player was, how fast they moved, where they looked and which keys
they pressed. Demo files are never part of this repository. Everything in them is data from outside, so nothing is
trusted: a damaged file gives what was readable up to the damage.
"""

from __future__ import annotations

from dataclasses import dataclass
import pathlib
import re
import struct

import numpy as np

HEADER_SIZE = 544
ENTRY = struct.Struct("<i64siifiii")  # type, title, flags, track, seconds, pictures, offset, length
# Sizes of the blocks that are only skipped: console command, view, end of part, event, weapon animation
SKIP = {2: 0, 3: 64, 4: 32, 6: 84, 7: 8}
MAX_MESSAGE = 1 << 20

MOMENT = np.dtype(
    [
        ("origin", "f4", 3), ("velocity", "f4", 3), ("yaw", "f4"), ("pitch", "f4"), ("eye", "f4"),
        ("ground", "i1"), ("water", "i1"), ("health", "i4"), ("ms", "u1"),
        ("forward", "f4"), ("side", "f4"), ("up", "f4"), ("buttons", "u2"),
    ]
)


@dataclass(slots=True)
class DemoPart:
    """The time a person spent on one map, one row per tick of the original game."""

    file: str
    map: str
    moments: np.ndarray  # MOMENT


def _text(raw: bytes) -> str:
    return raw.split(b"\0")[0].decode("latin1")


def read_demo(path: pathlib.Path) -> list[DemoPart]:
    """Raises `ValueError` when the file is no demo of the original game."""
    path = pathlib.Path(path)
    data = path.read_bytes()
    if len(data) < HEADER_SIZE or not data.startswith(b"HLDEMO\0"):
        raise ValueError(f"{path.name} is not a demo of the original game")
    version = struct.unpack_from("<i", data, 8)[0]
    if version != 5:
        raise ValueError(f"{path.name} has demo version {version}, only version 5 can be read")

    parts: list[DemoPart] = []
    rows: list[tuple[object, ...]] = []
    current = _text(data[16:276]).lower()

    def finish() -> None:
        if rows:
            parts.append(DemoPart(path.stem, current, np.array(rows, dtype=MOMENT)))
            rows.clear()

    for start, end in _sections(data):
        at = start
        try:
            while at + 9 <= end:
                kind = data[at]
                at += 9
                if kind in (0, 1):
                    size = struct.unpack_from("<i", data, at + 464)[0]
                    if not 0 <= size <= MAX_MESSAGE:
                        raise ValueError("odd message size")
                    # The game names the map file whenever it loads a level
                    for name in re.findall(rb"maps/([A-Za-z0-9_\-]{1,63})\.bsp", data[at + 468 : at + 468 + size]):
                        if (new := name.decode("ascii").lower()) != current:
                            finish()
                            current = new
                    if kind == 1 and (row := _moment(data, at)) is not None:
                        rows.append(row)
                    at += 468 + size
                elif kind == 5:
                    break
                elif kind == 8:
                    at += 24 + _size(data, at + 4)
                elif kind == 9:
                    at += 4 + _size(data, at)
                else:
                    at += SKIP[kind]
        except (struct.error, ValueError, KeyError):
            continue  # damaged from here on
    finish()
    return parts


def _size(data: bytes, at: int) -> int:
    size = int(struct.unpack_from("<i", data, at)[0])
    if not 0 <= size <= MAX_MESSAGE:
        raise ValueError("odd block size")
    return size


def _sections(data: bytes) -> list[tuple[int, int]]:
    """Where the parts of the file begin and end. A recording that was cut off has no list of parts."""
    directory = struct.unpack_from("<i", data, 540)[0]
    if not HEADER_SIZE <= directory <= len(data) - 4:
        return [(HEADER_SIZE, len(data))]
    count = struct.unpack_from("<i", data, directory)[0]
    sections = []
    for k in range(max(0, min(count, 64))):
        at = directory + 4 + k * ENTRY.size
        if at + ENTRY.size > len(data):
            break
        entry = ENTRY.unpack_from(data, at)
        if HEADER_SIZE <= entry[6] < directory:
            sections.append((entry[6], min(entry[6] + max(0, entry[7]), directory)))
    return sections or [(HEADER_SIZE, directory)]


def _moment(data: bytes, at: int) -> tuple[object, ...] | None:
    """One tick. Pauses and dead players give nothing."""
    f = struct.unpack_from("<58f", data, at + 4)
    i = struct.unpack_from("<58i", data, at + 4)
    ms, pitch, yaw, _roll, forward, side, up, buttons = struct.unpack_from("<2xBx6f2xH", data, at + 236)
    numbers = (*f[25:28], *f[22:25], yaw, pitch, f[30], forward, side, up)
    if ms == 0 or i[18] != 0 or i[35] <= 0 or not np.isfinite(numbers).all():
        return None
    return (f[25:28], f[22:25], yaw, pitch, f[30], min(i[20], 1), min(i[21], 3), i[35], ms, forward, side, up, buttons)
