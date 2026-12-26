"""
Rank 4: Reads how a person played in GoldSrc Reborn, out of a file that `goldsrc_reborn --record=<file>` wrote.

Gives the same as `demo_file` does for the original game. A file whose game was closed hard, or that is still being
written, gives everything up to its last whole line.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np

from goldsrc_gym.envs.demo_file import MOMENT, DemoPart

HEAD = "GSR_PLAY 1"
MAX_BYTES = 200 << 20
_MAP = re.compile(r"^[A-Za-z0-9_-]{1,63}$")
STANDING, DUCKED = 28.0, 12.0


def read_play(path: pathlib.Path) -> list[DemoPart]:
    """Raises `ValueError` when the file is no recording of GoldSrc Reborn."""
    path = pathlib.Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("the recording is too large")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or lines[0].strip() != HEAD:
        raise ValueError("this is no recording of GoldSrc Reborn")
    found: list[tuple[str, list[list[float]]]] = []
    for line in lines[1:]:
        words = line.split()
        if len(words) == 2 and words[0] == "map" and _MAP.match(words[1]):
            found.append((words[1].lower(), []))
        elif len(words) == 18 and words[0] == "at" and found:
            try:
                row = [float(w) for w in words[1:]]
            except ValueError:
                continue
            if np.isfinite(row).all() and max(map(abs, row)) < 1e6:
                found[-1][1].append(row)
    return [DemoPart(path.name, stem, _moments(np.array(rows))) for stem, rows in found if rows]


def _moments(r: np.ndarray) -> np.ndarray:
    m = np.zeros(len(r), dtype=MOMENT)
    m["ms"] = np.clip(r[:, 0], 0, 255)
    m["origin"], m["velocity"], m["yaw"], m["pitch"] = r[:, 1:4], r[:, 4:7], r[:, 7], r[:, 8]
    m["eye"] = np.where(r[:, 9] > 0, DUCKED, STANDING)
    m["ground"], m["water"], m["health"] = r[:, 10] > 0, np.clip(r[:, 11], 0, 3), np.clip(r[:, 12], -9999, 9999)
    m["forward"], m["side"], m["up"], m["buttons"] = r[:, 13], r[:, 14], r[:, 15], np.clip(r[:, 16], 0, 65535)
    return m
