"""
Rank 4: The bug inbox. One JSON file per proven bug, plus a log of everything that was thrown away.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
import pathlib
import re
import time
from typing import Any

from goldsrc_gym.types import ActionCmd

SCHEMA = "goldsrc-gym.bug-report.v1"
SAME_PLACE_UNITS = 128.0
VERDICTS = ("real", "false")
_ID = re.compile(r"^[a-z0-9_-]{1,96}$")

TITLES = {
    "L1_HULL_ALL_SOLID": "Player gets stuck inside solid geometry",
    "L1_ENGINE_WORKER_CRASH": "Engine crashes or freezes",
    "L1_NAN_OR_INF": "Player state contains invalid numbers",
    "L1_PLATFORM_SLIP": "Player slides on a moving platform",
    "L1_PLATFORM_SLIP_JUMP_KEY": "Player slides on a moving platform while the jump key is held",
    "L1_PLATFORM_JUMP": "Jumping on a moving platform throws the player off",
    "L1_CRATE_STUCK": "Crate cannot be moved",
    "L1_BROKEN_BUT_THERE": "Broken crate or glass is still there",
    "L1_BROKE_WRONGLY": "Unbreakable glass breaks",
    "L1_DID_NOT_BREAK": "Crate or glass does not break",
    "L1_DEAD_BUTTON": "Button or wheel moves nothing",
    "L1_MOVER_STOPPED": "Door, lift or train stops on its way",
    "L1_BUTTON_LEFT_BEHIND": "Lift leaves its button behind",
    "L1_MAP_LOOP": "Game keeps changing between two maps",
    "L1_ARMED_AT_START": "Campaign starts with weapons",
}
# How far apart two alarms on a moving platform may be and still have the same cause. The jump rules can fire wherever
# the platform is at that moment. A slide without the jump key belongs to a place on the route, such as a barrier.
ON_PLATFORMS = {"L1_PLATFORM_SLIP": 512.0, "L1_PLATFORM_SLIP_JUMP_KEY": math.inf, "L1_PLATFORM_JUMP": math.inf}


def default_bugs_dir() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym" / "bugs"


@dataclass(slots=True)
class BugReport:
    """A bug that happened again every time it was replayed from a fresh start."""

    rule: str
    map: str
    at: tuple[float, float, float]
    start_map: str
    trace: list[ActionCmd]
    severity: str
    escape: str
    replays: str
    needed_actions: int
    original_actions: int
    engine_build: str
    summary: str
    found: float = field(default_factory=time.time)
    seen: int = 1
    verdict: str | None = None
    issue_url: str | None = None

    @property
    def id(self) -> str:
        spot = "_".join(str(round(v / SAME_PLACE_UNITS)).replace("-", "m") for v in self.at)
        return f"{self.map}_{self.rule}_{spot}".lower()

    @property
    def title(self) -> str:
        return TITLES.get(self.rule, self.summary)

    @property
    def level(self) -> str:
        """`blocker` when the game cannot go on, otherwise `problem`."""
        return "blocker" if self.severity in ("The player cannot continue", "The game stops") else "problem"

    @property
    def seconds(self) -> float:
        return sum(c.step_ticks * c.fixed_dt for c in self.trace)

    @property
    def how(self) -> str:
        """The shortest known way to the bug, in words."""
        start = f"Start `{self.start_map}` directly" + ("" if self.start_map == self.map else f" and go to `{self.map}`")
        if self.needed_actions == 0:
            return f"{start} and wait {self.seconds:.1f} seconds without doing anything"
        return f"{start}, then {self.seconds:.1f} seconds of play in which {self.needed_actions} inputs matter"

    def same_bug(self, rule: str, map_stem: str, at: tuple[float, float, float]) -> bool:
        return (
            self.rule == rule
            and self.map == map_stem
            and math.dist(self.at, at) <= ON_PLATFORMS.get(rule, SAME_PLACE_UNITS)
        )

    def markdown(self) -> str:
        """Issue draft. Contains no local paths."""
        x, y, z = self.at
        direct = (
            "- **Not checked:** the map was started directly. A player who arrives from the previous map may not be affected\n"
            if self.start_map == self.map
            else ""
        )
        return (
            f"## {self.title} on `{self.map}`\n\n"
            f"- **Where:** `{self.map}.bsp` (`setpos {x:.0f} {y:.0f} {z:.0f}`)\n"
            f"- **How bad:** {self.severity}. {self.escape}\n"
            f"- **Proof:** happened in {self.replays} replays from a fresh start of `{self.start_map}`\n"
            f"- **How to repeat:** {self.how}\n{direct}"
            f"- **Engine build:** `{self.engine_build}`\n\n"
            f"Found by a goldsrc-gym debug bot. To watch it, save the recording and run "
            f"`goldsrc_reborn --base=<Half-Life folder> --replay={self.id}.replay`.\n"
        )

    def replay_file(self) -> str:
        """Recording for `goldsrc_reborn --replay=<file>`."""
        lines = ["GSR_QA_REPLAY 1", f"map {self.start_map}"]
        if self.rule != "L1_ENGINE_WORKER_CRASH":
            lines.append("end " + " ".join(f"{v:.4f}" for v in self.at))
        for c in self.trace:
            numbers = (c.forward_move, c.side_move, c.up_move, c.delta_yaw_deg, c.delta_pitch_deg)
            lines.append(f"in {c.step_ticks} " + " ".join(f"{v:.9g}" for v in numbers) + f" {c.button_mask} {c.weapon_select}")
        return "\n".join(lines) + "\n"


class BugStore:
    """Keeps each bug once. Safe to read from another process while a hunt is writing."""

    def __init__(self, folder: pathlib.Path | None = None) -> None:
        self.folder = folder or default_bugs_dir()
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, bug_id: str) -> pathlib.Path:
        if not _ID.match(bug_id):
            raise ValueError(f"Not a bug id: {bug_id!r}")
        return self.folder / f"{bug_id}.json"

    def _save(self, report: BugReport) -> None:
        payload = {"schema": SCHEMA, "id": report.id, **asdict(report)}
        path = self._path(report.id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # Windows: a reader has the file open right now
                if attempt == 19:
                    raise
                time.sleep(0.01)
        path.with_suffix(".replay").write_text(report.replay_file(), encoding="ascii", newline="\n")
        path.with_suffix(".md").write_text(report.markdown(), encoding="utf-8")

    def all(self) -> list[BugReport]:
        out = []
        for path in sorted(self.folder.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.pop("schema", None) != SCHEMA:
                    continue
                data.pop("id")
                data["at"] = tuple(data["at"])
                data["trace"] = [ActionCmd(**c) for c in data["trace"]]
                out.append(BugReport(**data))
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return out

    def get(self, bug_id: str) -> BugReport | None:
        self._path(bug_id)
        return next((r for r in self.all() if r.id == bug_id), None)

    def find(self, rule: str, map_stem: str, at: tuple[float, float, float]) -> BugReport | None:
        return next((r for r in self.all() if r.same_bug(rule, map_stem, at)), None)

    def add(self, report: BugReport) -> BugReport:
        """
        Store a new bug, or count another sighting of a known one and return that one.

        A known bug keeps the shorter recording. After an engine change it takes the new one, because the old one may
        no longer lead to the bug.
        """
        known = self.find(report.rule, report.map, report.at)
        if known is None:
            self._save(report)
            return report
        known.seen += 1
        if report.engine_build != known.engine_build or len(report.trace) < len(known.trace):
            known.trace, known.start_map, known.engine_build = report.trace, report.start_map, report.engine_build
            known.needed_actions, known.original_actions = report.needed_actions, report.original_actions
            known.severity, known.escape, known.replays = report.severity, report.escape, report.replays
        self._save(known)
        return known

    def saw_again(self, report: BugReport) -> None:
        current = self.get(report.id)  # the verdict may have changed since `report` was read
        if current is not None:
            current.seen += 1
            self._save(current)

    def judge(self, bug_id: str, verdict: str | None) -> bool:
        if verdict is not None and verdict not in VERDICTS:
            return False
        report = self.get(bug_id)
        if report is None:
            return False
        report.verdict = verdict
        self._save(report)
        return True

    def link_issue(self, bug_id: str, url: str) -> None:
        report = self.get(bug_id)
        if report is not None:
            report.issue_url = url
            self._save(report)

    def trust(self) -> tuple[int, int]:
        """`(real, judged)` over everything a person has judged."""
        verdicts = [r.verdict for r in self.all() if r.verdict is not None]
        return verdicts.count("real"), len(verdicts)

    def log_discarded(self, **facts: Any) -> None:
        with (self.folder / "discarded.log").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": round(time.time()), **facts}) + "\n")
