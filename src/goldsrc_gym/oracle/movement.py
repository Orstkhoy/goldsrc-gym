"""
Rank 3: Judges whether the engine moves a player like the original game does.

The input is a list of short steps. For each one, a recording says where the original game put the player, and the
engine was asked to do the same with the same keys. A single difference proves little, because a door or a crate may
have been somewhere else in the recording. So the steps are sorted by what the player was doing, and only a kind of
movement that differs again and again, on several maps, counts as a difference of the engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STEP = np.dtype(
    [
        ("map", "U64"), ("file", "U64"),
        ("start", "f4", 3), ("start_velocity", "f4", 3), ("yaw", "f4"), ("pitch", "f4"),
        ("original", "f4", 3), ("original_velocity", "f4", 3), ("engine", "f4", 3), ("engine_velocity", "f4", 3),
        ("seconds", "f4"), ("ground_before", "?"), ("ground_after", "?"), ("water", "i1"),
        ("ducked", "?"), ("half_ducked", "?"), ("jump_held_before", "?"), ("buttons", "i4"), ("moves", "?"),
        ("hurt", "?"), ("pushed", "f4"), ("inside_solid", "?"),
    ]
)  # fmt: skip
JUMP, DUCK = 2, 4

# What the player was doing. The first one that fits counts.
KINDS = (
    "swimming under water", "swimming at the surface", "wading", "jumping", "climbing or floating", "falling or flying",
    "landing", "walking off an edge", "starting to crouch", "crouch walking", "crouching and stopping", "walking",
    "stopping", "standing",
)  # fmt: skip


@dataclass(slots=True)
class MovementRules:
    min_miss: float = 1.0  # units. The engine normally ends within 0.1 units after 0.08 seconds
    min_miss_share: float = 0.08  # of the distance that was walked
    min_steps: int = 50
    min_maps: int = 3
    min_share: float = 0.25  # of all steps of this kind


@dataclass(slots=True)
class KindResult:
    kind: str
    steps: int
    maps: int
    differ: int
    differs: bool
    miss: float  # median distance of the steps that differ
    original_speed: float
    engine_speed: float
    height: float  # median of how much higher the engine puts the player
    example: dict[str, object] | None = None

    @property
    def share(self) -> float:
        return self.differ / max(1, self.steps)


@dataclass(slots=True)
class Surroundings:
    """A place where something stood in the way, or was missing, in only one of the two games."""

    map: str
    at: tuple[int, int, int]
    steps: int
    what: str


@dataclass(slots=True)
class MovementResult:
    steps: int
    compared: int
    exact: float  # share of compared steps that end within 0.1 units
    left_out: dict[str, int]
    kinds: list[KindResult]
    places: list[Surroundings] = field(default_factory=list)

    @property
    def differences(self) -> list[KindResult]:
        return [k for k in self.kinds if k.differs]


def _length(v: np.ndarray) -> np.ndarray:
    return np.linalg.norm(v, axis=1)


def _flat_speed(v: np.ndarray) -> np.ndarray:
    return np.hypot(v[:, 0], v[:, 1])


def left_out(steps: np.ndarray) -> np.ndarray:
    """Why a step says nothing about the engine, or an empty text."""
    why = np.full(len(steps), "", dtype="U40")
    why[steps["half_ducked"]] = "in the middle of crouching"  # the recording does not say how far
    why[steps["jump_held_before"]] = "jump key was already held"
    why[steps["pushed"] > 1.5] = "carried or pushed by something"
    why[steps["hurt"]] = "was hurt"
    why[steps["inside_solid"]] = "something is in this place"
    return why


def kind_of(steps: np.ndarray) -> np.ndarray:
    """What the player was doing, as an index into `KINDS`."""
    speed = _flat_speed(steps["start_velocity"])
    before, after, air = steps["ground_before"], steps["ground_after"], ~steps["ground_before"]
    duck_key = (steps["buttons"] & DUCK) != 0
    fall = steps["original_velocity"][:, 2] - steps["start_velocity"][:, 2]
    no_gravity = air & ~after & (np.abs(fall) < 200.0 * steps["seconds"])  # normal gravity is 800
    fits = [
        steps["water"] >= 3,
        steps["water"] == 2,
        steps["water"] == 1,
        before & ((steps["buttons"] & JUMP) != 0),
        no_gravity,
        air & ~after,
        air & after,
        before & ~after,
        ~steps["ducked"] & duck_key,
        steps["ducked"] & steps["moves"],
        steps["ducked"],
        steps["moves"],
        speed >= 1.0,
    ]
    return np.select(fits, range(len(fits)), default=len(fits))


def judge(steps: np.ndarray, rules: MovementRules | None = None) -> MovementResult:
    rules = rules or MovementRules()
    why = left_out(steps)
    s = steps[why == ""]
    miss = _length(s["engine"] - s["original"])
    walked, ours = _length(s["original"] - s["start"]), _length(s["engine"] - s["start"])
    differs = miss > np.maximum(rules.min_miss, rules.min_miss_share * walked)

    # The surroundings differ, not the movement: only one of the two players was stopped or had a floor
    dz_original, dz_engine = s["original"][:, 2] - s["start"][:, 2], s["engine"][:, 2] - s["start"][:, 2]
    dry = s["water"] < 2
    no_floor = differs & dry & s["ground_before"] & s["ground_after"] & (np.abs(dz_original) < 1.0) & (dz_engine < -2.0)
    floor = differs & dry & ~s["ground_before"] & ~s["ground_after"] & (dz_original < -2.0) & (np.abs(dz_engine) < 0.1)
    held = differs & (ours < 0.5 * walked - 0.5) & ~no_floor
    free = differs & (walked < 0.5 * ours - 0.5) & ~no_floor
    around = no_floor | floor | held | free
    what = np.select([no_floor, floor, held], ["a floor is missing", "a floor is too much", "something is in the way"], "nothing stops the player")

    kinds = []
    kind = kind_of(s)
    for k, name in enumerate(KINDS):
        here = (kind == k) & ~around
        if not here.any():
            continue
        bad = here & differs
        maps = len(set(s["map"][bad].tolist()))
        share = bad.sum() / here.sum()
        shown = bad if bad.any() else here
        result = KindResult(
            name, int(here.sum()), maps, int(bad.sum()),
            bool(bad.sum() >= rules.min_steps and maps >= rules.min_maps and share >= rules.min_share),
            float(np.median(miss[bad])) if bad.any() else 0.0,
            float(np.median(_flat_speed(s["original_velocity"][shown]))),
            float(np.median(_flat_speed(s["engine_velocity"][shown]))),
            float(np.median((dz_engine - dz_original)[shown])),
        )  # fmt: skip
        if bad.any():
            result.example = _example(s[bad], miss[bad])
        kinds.append(result)
    reasons, counts = np.unique(why[why != ""], return_counts=True)
    return MovementResult(
        len(steps), len(s), float((miss < 0.1).mean()) if len(s) else 0.0,
        dict(sorted(zip(reasons.tolist(), counts.tolist()), key=lambda x: -x[1])), kinds, _places(s[around], what[around]),
    )  # fmt: skip


def _example(steps: np.ndarray, miss: np.ndarray) -> dict[str, object]:
    """The most ordinary of the steps that differ, so that a person can try it."""
    e = steps[int(np.argsort(miss, kind="stable")[len(miss) // 2])]
    return {
        "map": str(e["map"]), "file": str(e["file"]), "at": [round(float(v), 1) for v in e["start"]],
        "yaw": round(float(e["yaw"]), 1), "pitch": round(float(e["pitch"]), 1), "seconds": round(float(e["seconds"]), 3),
        "original": [round(float(v), 2) for v in e["original"] - e["start"]],
        "engine": [round(float(v), 2) for v in e["engine"] - e["start"]],
    }  # fmt: skip


def _places(steps: np.ndarray, what: np.ndarray, min_steps: int = 3) -> list[Surroundings]:
    found: dict[tuple[str, str, tuple[int, ...]], list[np.ndarray]] = {}
    for step, text in zip(steps, what.tolist()):
        cell = tuple(int(v) for v in np.floor(step["start"] / 128.0))
        found.setdefault((str(step["map"]), text, cell), []).append(step["start"])
    places = [
        Surroundings(m, tuple(int(v) for v in np.median(at, axis=0).round()), len(at), text)  # type: ignore[arg-type]
        for (m, text, _), at in found.items()
        if len(at) >= min_steps
    ]
    return sorted(places, key=lambda p: (-p.steps, p.map, p.at))
