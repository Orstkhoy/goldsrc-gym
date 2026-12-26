"""
Rank 4: Turns what a player sees and feels into words, and into a list of things they could do next.

Only what the player's own rays reach counts as seen, so nothing here looks through walls. What was seen once is
remembered for the rest of the life.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import math

import numpy as np

from goldsrc_gym.envs.map_things import ITEM, USABLE, Thing
from goldsrc_gym.types import LocomotionFlags, Observation

FOV_X_DEG, FOV_Y_DEG = 90.0, 60.0
METER = 39.37  # Half-Life units
SEE_UNITS = 1400.0
REACH_UNITS = 72.0
MAX_OPTIONS = 9
CORNERS = np.array([[a, b, c] for a in (0.1, 0.9) for b in (0.1, 0.9) for c in (0.1, 0.9)])
WAY_UNITS = 112.0  # shorter than this is a wall, not a way


def wrap(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def reaches(points: np.ndarray, eye: np.ndarray, yaw: float, pitch: float, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For points (..., 3): which ones a ray of the eyes reaches, and where they are on the screen, 0 to 1 when inside."""
    d = points - eye
    flat, far = np.hypot(d[..., 0], d[..., 1]), np.linalg.norm(d, axis=-1)
    side = (np.degrees(np.arctan2(d[..., 1], d[..., 0])) - yaw + 180.0) % 360.0 - 180.0
    up = np.degrees(np.arctan2(d[..., 2], np.maximum(flat, 1e-3))) + pitch  # positive pitch looks down
    sx, sy = 0.5 - side / FOV_X_DEG, 0.5 - up / FOV_Y_DEG
    inside = (sx >= 0) & (sx < 1) & (sy >= 0) & (sy < 1)
    rows, cols = depth.shape
    ray = depth[np.clip((sy * rows).astype(int), 0, rows - 1), np.clip((sx * cols).astype(int), 0, cols - 1)]
    return inside & (ray >= far - 32.0), sx, sy


@dataclass(slots=True)
class Option:
    """Something the player could want next."""

    id: str
    word: str
    at: tuple[float, float, float]
    angle: float  # degrees from where they look, left is positive
    up: float  # degrees above or below where they look
    distance: float  # units
    seen_now: bool
    note: str
    box: tuple[float, float, float, float] | None = None  # on the screen, 0 to 1: left, top, right, bottom
    usable: bool = False  # pressing use here does something
    jump: bool = False  # somebody jumped or ducked here
    duck: bool = False
    climb: bool = False  # and here they climbed, where a jump lets go of the ladder
    hit: bool = False  # somebody hit something here
    exact: bool = False  # the way there matters, not only the place

    @property
    def where(self) -> str:
        a = abs(self.angle)
        side = "left" if self.angle > 0 else "right"
        return "ahead" if a < 12 else f"ahead on the {side}" if a < 50 else f"on the {side}" if a < 130 else "behind me"

    def line(self) -> str:
        height = " above me" if self.up > 25 else " below me" if self.up < -25 else ""
        seen = "" if self.seen_now else ", I remember it"
        return f"- {self.id}: {self.distance / METER:.0f} m, {self.where}{height}{seen}. {self.note}"


def eyes(obs: Observation) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Where the eyes are, where they look, and how far each ray goes."""
    ducked = bool(obs.locomotion_flags & LocomotionFlags.DUCKING)
    eye = np.array([float(obs.origin_g[0]), float(obs.origin_g[1]), float(obs.origin_g[2]) + (12.0 if ducked else 28.0)])
    depth = obs.ray_depth_q16[::2, ::2].astype(np.float32) * (4096.0 / 65535.0)
    return eye, float(obs.view_angles_deg[0]), float(obs.view_angles_deg[1]), depth


@dataclass(slots=True)
class _Known:
    thing: Thing
    reached: int = 0
    used: int = 0
    gave_up: int = 0


@dataclass(slots=True)
class Senses:
    """What one player knows about the map they are on."""

    read_map: Callable[[str], list[Thing]]
    stem: str = ""
    things: list[Thing] = field(default_factory=list)
    known: dict[str, _Known] = field(default_factory=dict)
    options: list[Option] = field(default_factory=list)
    _mins: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    _maxs: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    items: list[Thing] = field(default_factory=list)
    events: deque[str] = field(default_factory=lambda: deque(maxlen=6))

    def new_life(self) -> None:
        """After a death, the map is the same, but everything on it is back at its start."""
        self.known.clear()

    def look(self, obs: Observation, stem: str, been: Callable[[float, float, float], bool]) -> list[Option]:
        if stem != self.stem:
            everything = self.read_map(stem)
            self.stem, self.things = stem, [t for t in everything if t.word != ITEM]
            self.items = [t for t in everything if t.word == ITEM]  # his rays cannot tell them apart yet, so he does not see them
            self._mins = np.array([thing.mins for thing in self.things], dtype=float).reshape(-1, 3)
            self._maxs = np.array([thing.maxs for thing in self.things], dtype=float).reshape(-1, 3)
            self.known.clear()
        eye, yaw, pitch, depth = eyes(obs)
        found: list[Option] = []
        boxes = self._see(eye, yaw, pitch, depth)
        for index, thing in enumerate(self.things):
            box = boxes.get(index)
            if box is None and thing.id not in self.known:
                continue
            known = self.known.setdefault(thing.id, _Known(thing))
            found.append(self._option(known, eye, yaw, pitch, box))
        found.sort(key=lambda o: (not o.seen_now, o.distance))
        self.options = self._ways(eye, yaw, pitch, depth, been) + found[:MAX_OPTIONS]
        return self.options

    def _see(self, eye: np.ndarray, yaw: float, pitch: float, depth: np.ndarray) -> dict[int, tuple[float, float, float, float]]:
        """The things that at least one ray reaches, by their index, and the box around each on the screen."""
        nearest = np.clip(eye, self._mins, self._maxs)
        close = np.flatnonzero(np.linalg.norm(nearest - eye, axis=1) <= SEE_UNITS)
        if not len(close):
            return {}
        lo, hi = self._mins[close], self._maxs[close]
        points = np.concatenate([nearest[close][:, None], ((lo + hi) / 2.0)[:, None], lo[:, None] + CORNERS * (hi - lo)[:, None]], axis=1)
        hit, sx, sy = reaches(points, eye, yaw, pitch, depth)
        seen = np.any(hit, axis=1)
        sx, sy = np.clip(sx, 0.0, 1.0), np.clip(sy, 0.0, 1.0)
        boxes = np.stack([sx.min(1), sy.min(1), sx.max(1), sy.max(1)], axis=1)
        return {int(close[k]): (float(b[0]), float(b[1]), float(b[2]), float(b[3])) for k, b in enumerate(boxes) if seen[k]}

    @staticmethod
    def _option(
        known: _Known, eye: np.ndarray, yaw: float, pitch: float, box: tuple[float, float, float, float] | None
    ) -> Option:
        thing = known.thing
        at = np.clip(eye, thing.mins, thing.maxs)
        d = at - eye
        distance = float(np.linalg.norm(d))
        if known.used:
            note = f"I used it {known.used} times."
        elif known.reached:
            note = "I was there."
        elif known.gave_up:
            note = "I could not get there."
        else:
            note = "New to me."
        middle = thing.middle
        side = math.degrees(math.atan2(middle[1] - eye[1], middle[0] - eye[0]))
        up = math.degrees(math.atan2(d[2], max(math.hypot(d[0], d[1]), 1.0))) + pitch
        return Option(thing.id, thing.word, middle, wrap(side - yaw), up, distance, box is not None, note, box, thing.word in USABLE)

    @staticmethod
    def _ways(
        eye: np.ndarray, yaw: float, pitch: float, depth: np.ndarray, been: Callable[[float, float, float], bool]
    ) -> list[Option]:
        rows, cols = depth.shape
        level = -pitch - ((np.arange(rows) + 0.5) / rows - 0.5) * FOV_Y_DEG
        row = int(np.argmin(np.abs(level)))
        ways = []
        for name, part in (("way_left", slice(0, cols // 3)), ("way_ahead", slice(cols // 3, cols - cols // 3)),
                           ("way_right", slice(cols - cols // 3, cols))):  # fmt: skip
            column = part.start + int(np.argmax(depth[row, part]))
            far = float(depth[row, column])
            if far < WAY_UNITS:
                continue
            angle = FOV_X_DEG * (0.5 - (column + 0.5) / cols)
            go = min(far - 40.0, 480.0)
            a = math.radians(yaw + angle)
            steps = [go * k / 6.0 for k in range(1, 7)]
            new = sum(not been(eye[0] + math.cos(a) * s, eye[1] + math.sin(a) * s, eye[2] - 28.0) for s in steps)
            note = "Not explored yet." if new >= 4 else "Partly explored." if new else "I know this way."
            at = (eye[0] + math.cos(a) * go, eye[1] + math.sin(a) * go, float(eye[2]))
            ways.append(Option(name, "way", at, angle, 0.0, far, True, note))
        a = math.radians(yaw + 180.0)
        back = (eye[0] + math.cos(a) * 300.0, eye[1] + math.sin(a) * 300.0, float(eye[2]))
        ways.append(Option("way_back", "way", back, 180.0, 0.0, 300.0, False, "Turn around."))
        return ways

    def reached(self, option_id: str) -> None:
        if option_id in self.known:
            self.known[option_id].reached += 1

    def used(self, option_id: str) -> None:
        if option_id in self.known:
            self.known[option_id].used += 1

    def gave_up(self, option_id: str) -> None:
        if option_id in self.known:
            self.known[option_id].gave_up += 1

    def words(self, obs: Observation, *, places: int, since_new_s: float, body: str = "", wish: str = "") -> str:
        """The situation in the first person, the way it goes into the language model."""
        flags = obs.locomotion_flags
        stand = (
            "I hang on a ladder" if flags & LocomotionFlags.ON_LADDER
            else "I swim" if flags & LocomotionFlags.IN_WATER
            else "I stand on the ground" if flags & LocomotionFlags.ON_GROUND
            else "I am in the air"
        )  # fmt: skip
        people = int(np.count_nonzero((obs.ray_mat_entity[::2, ::2] & 0x0F) == 3))
        speed = math.hypot(float(obs.velocity_g[0]), float(obs.velocity_g[1]))
        lines = [
            f"Map {self.stem}. Health {obs.health} of 100. {stand}{', I am not moving' if speed < 20 else ''}.",
            f"I know {places} places here. The last new one was {since_new_s:.0f} seconds ago.",
        ]
        if people:
            lines.append("I see somebody." if people < 12 else "Somebody is right in front of me.")
        if body:
            lines.append(body)
        if self.events:
            lines.append("What just happened: " + " ".join(self.events))
        if wish:
            lines.append(wish)
        lines.append("I can go to:")
        lines += [o.line() for o in self.options]
        return "\n".join(lines)

