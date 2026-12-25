"""
Rank 6: Compares the engine's movement with recordings of the original game, on many maps at once.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import dataclasses
import json
import pathlib

import numpy as np

from goldsrc_gym.envs.demo_file import DemoPart, read_demo
from goldsrc_gym.envs.movement_compare import TICKS, compare_part
from goldsrc_gym.envs.worker_pool import EngineWorkerConfig
from goldsrc_gym.oracle.movement import STEP, KindResult, MovementResult, judge

PIECE = 6000  # ticks, about a minute of play, so that a long map does not hold up the rest


def default_folder() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym" / "compare"


def find_demos(paths: Sequence[pathlib.Path]) -> list[pathlib.Path]:
    found = []
    for path in paths:
        found += sorted(path.rglob("*.dem")) if path.is_dir() else [path]
    return found


def pieces(part: DemoPart) -> list[DemoPart]:
    m = part.moments
    # One row more on both sides, because a step needs the row before and after it
    return [
        DemoPart(part.file, part.map, m[max(0, k - 1) : k + PIECE + TICKS])
        for k in range(0, len(m), PIECE)
        if len(m[k : k + PIECE]) > 4 * TICKS
    ]


def compare(
    demos: Sequence[pathlib.Path], config: EngineWorkerConfig, *, workers: int = 8, say: Callable[[str], None] = print
) -> MovementResult:
    work = []
    for path in demos:
        try:
            work += [piece for part in read_demo(path) for piece in pieces(part)]
        except (OSError, ValueError) as exc:
            say(f"[COMPARE] Left out: {exc}")
    if not work:
        raise ValueError("No recording with enough play in it")
    maps = len({p.map for p in work})
    minutes = sum(int(p.moments["ms"].sum()) for p in work) / 60_000
    say(f"[COMPARE] {minutes:.0f} minutes of play on {maps} maps")
    steps, failed, first_error = [np.zeros(0, dtype=STEP)], 0, ""
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(work)))) as pool:
        jobs = {pool.submit(compare_part, piece, dataclasses.replace(config)): piece for piece in work}
        for job in as_completed(jobs):
            try:
                steps.append(job.result())
            except (OSError, RuntimeError, TimeoutError) as exc:
                failed += 1
                first_error = first_error or f"{jobs[job].map}: {str(exc)[:200]}"
    if failed == len(work):
        raise RuntimeError(first_error)
    if failed:
        say(f"[COMPARE] {failed} of {len(work)} pieces could not be played. The first one: {first_error}")
    return judge(np.concatenate(steps))


def _sentence(k: KindResult) -> str:
    text = f"**{k.kind.capitalize()}** differs in {k.share:.0%} of {k.steps} steps, on {k.maps} maps. "
    if abs(k.engine_speed - k.original_speed) >= max(3.0, 0.03 * k.original_speed):
        text += f"Speed afterwards: {k.original_speed:.0f} units per second in the original, {k.engine_speed:.0f} in the engine. "
    if abs(k.height) >= 0.5:
        text += f"The engine puts the player {abs(k.height):.1f} units {'higher' if k.height > 0 else 'lower'}. "
    return text + f"Usual distance between the two after 0.08 seconds: {k.miss:.1f} units."


def report(result: MovementResult, *, engine_build: str = "unknown", places: int = 25) -> str:
    """A text for people. Contains no local paths."""
    lines = ["# The engine compared with the original game", ""]
    lines += [
        f"{result.compared} short steps of a recorded person were repeated in the engine (build `{engine_build}`). "
        f"{result.exact:.0%} of them ended within 0.1 units of the original.", "",
    ]  # fmt: skip
    found = result.differences
    lines += [f"## {len(found)} kinds of movement differ" if found else "## No kind of movement differs", ""]
    for k in sorted(found, key=lambda k: -k.share):
        lines += [f"- {_sentence(k)}"]
        if k.example:
            e = k.example
            x, y, z = e["at"]  # type: ignore[misc]
            lines += [
                f"  Example: `{e['map']}`, `setpos {x} {y} {z}`, looking at {e['yaw']}, {e['pitch']}. In {e['seconds']} seconds "
                f"the original moved by {e['original']}, the engine by {e['engine']}."
            ]
    lines += ["", "## All kinds of movement", "", "| Movement | Steps | Differ | Original speed | Engine speed |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {k.kind} | {k.steps} | {k.share:.0%} | {k.original_speed:.0f} | {k.engine_speed:.0f} |" for k in result.kinds]
    if result.places:
        lines += [
            "", "## Places where only one of the two was stopped", "",
            "Often a door, a lift or a crate was somewhere else in the recording. If not, a wall or a floor is wrong.", "",
        ]  # fmt: skip
        lines += [f"- `{p.map}` {p.at[0]} {p.at[1]} {p.at[2]}: {p.what} ({p.steps} steps)" for p in result.places[:places]]
        if len(result.places) > places:
            lines += [f"- and {len(result.places) - places} more places, all in the JSON file"]
    lines += ["", "## Left out", ""] + [f"- {n} steps: {why}" for why, n in result.left_out.items()]
    return "\n".join(lines) + "\n"


def save(result: MovementResult, text: str, folder: pathlib.Path) -> pathlib.Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "movement.json").write_text(json.dumps(dataclasses.asdict(result), indent=1), encoding="utf-8")
    out = folder / "movement.md"
    out.write_text(text, encoding="utf-8")
    return out
