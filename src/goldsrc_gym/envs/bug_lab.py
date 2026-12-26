"""
Rank 4: Turns an alarm into a proven, short, readable bug report, or throws it away.

1. Replay the recording 3 times from a fresh start. It must happen every time, at the same spot.
2. For a stuck player: let several players try to get free. If everyone manages, it is not a bug.
3. Shorten the recording while the bug still happens.
4. Replay the short recording 3 times again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import hashlib
import math
import pathlib
import time

import numpy as np

from goldsrc_gym.envs.bug_store import ON_PLATFORMS, BugReport
from goldsrc_gym.envs.worker_pool import EngineWorkerConfig, EngineWorkerHandle, EngineWorkerPool
from goldsrc_gym.oracle.watchdogs import CRATES_AND_GLASS, BugWatchdogSuite
from goldsrc_gym.types import ActionCmd, BugFinding, ButtonMask

REPLAYS = 3
SAME_SPOT_UNITS = 64.0
ESCAPE_DECISIONS = 300
CRASH = "L1_ENGINE_WORKER_CRASH"
STUCK = "L1_HULL_ALL_SOLID"


@dataclass(frozen=True, slots=True)
class Hit:
    """Where and when a rule raised the alarm during a replay."""

    rule: str
    map: str
    at: tuple[float, float, float]
    step: int

    def same_as(self, other: Hit) -> bool:
        return (
            self.rule == other.rule
            and self.map == other.map
            and (self.rule == CRASH or math.dist(self.at, other.at) <= ON_PLATFORMS.get(self.rule, SAME_SPOT_UNITS))
        )


def engine_build_id(binary: pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest()[:12]


def actions_that_matter(trace: Sequence[ActionCmd]) -> int:
    """How many recorded actions are more than waiting."""
    return sum(1 for c in trace if c != ActionCmd(step_ticks=c.step_ticks))


def random_actions(rng: np.random.Generator, step_ticks: int) -> ActionCmd:
    """Everything a stuck player would try: all directions, jumping, ducking, using and hitting."""
    buttons = (0, ButtonMask.JUMP, ButtonMask.DUCK, ButtonMask.JUMP | ButtonMask.DUCK, ButtonMask.USE, ButtonMask.ATTACK1)
    return ActionCmd(
        forward_move=float(rng.choice((1.0, 1.0, -1.0, 0.0))),
        side_move=float(rng.choice((0.0, 1.0, -1.0))),
        delta_yaw_deg=float(rng.choice((0.0, 8.0, -8.0, 30.0, -30.0))),
        button_mask=int(buttons[int(rng.integers(len(buttons)))]),
        step_ticks=step_ticks,
    )


class BugLab:
    """Examines alarms on a pool of engines that all start on the same map."""

    def __init__(self, pool: EngineWorkerPool, *, engine_build: str = "unknown", shorten_s: float = 60.0) -> None:
        self.pool = pool
        self.engine_build = engine_build
        self.shorten_s = float(shorten_s)

    def replay(
        self, traces: Sequence[Sequence[ActionCmd]], rule: str, wanted: Callable[[Hit], bool] = lambda _hit: True
    ) -> list[Hit | None]:
        """
        Replay each trace from a fresh start and return the first alarm of `rule` that is `wanted`.

        One recording can contain several alarms, such as a player who is stuck for a moment before the real bug.
        """
        hits: list[Hit | None] = []
        n = self.pool.num_envs
        for start in range(0, len(traces), n):
            hits += self._replay_batch(traces[start : start + n], rule, wanted)
        return hits

    def _replay_batch(
        self, traces: Sequence[Sequence[ActionCmd]], rule: str, wanted: Callable[[Hit], bool]
    ) -> list[Hit | None]:
        self.pool.reset()
        hits: list[Hit | None] = [None] * len(traces)
        suites = [BugWatchdogSuite() for _ in traces]

        def look(i: int, step: int, worker: EngineWorkerHandle) -> bool:
            obs = worker.shm.buffer.read_observation(copy_arrays=False)
            tel = worker.shm.buffer.read_oracle_telemetry()
            for f in suites[i].evaluate(obs, tel, traces[i][step], 0):
                hit = Hit(f.rule_id, f.map_stem, f.origin_g, step)
                if f.rule_id == rule and wanted(hit):
                    hits[i] = hit
                    return True
            return False

        padded = [*traces, *[None] * (self.pool.num_envs - len(traces))]
        _, outcomes = self.pool.replay(padded, on_step=look)
        for i, outcome in enumerate(outcomes[: len(traces)]):
            if outcome.crash is not None and rule == CRASH:
                hit = Hit(CRASH, outcome.crash.map_stem, outcome.crash.origin_g, outcome.steps)
                hits[i] = hit if wanted(hit) else None
        return hits

    def _confirmed(self, trace: Sequence[ActionCmd], expected: Hit) -> tuple[int, Hit | None]:
        """How many of `REPLAYS` fresh replays hit the same spot, and the first of those hits."""
        hits = [h for h in self.replay([trace] * REPLAYS, expected.rule, expected.same_as) if h is not None]
        return len(hits), hits[0] if hits else None

    def try_to_escape(self, trace: Sequence[ActionCmd]) -> tuple[int, int, int]:
        """
        Let every engine reach the stuck position, then try everything to get free.

        Returns `(players who got free, players, decisions the slowest of them needed)`.
        """
        self.pool.reset()
        _, outcomes = self.pool.replay([trace] * self.pool.num_envs)
        players = [i for i, o in enumerate(outcomes) if o.arrived]
        rng = np.random.default_rng(len(trace))
        ticks = trace[-1].step_ticks
        freed: dict[int, int] = {}
        actions: list[ActionCmd] = []
        for t in range(ESCAPE_DECISIONS):
            if t % 6 == 0:
                actions = [random_actions(rng, ticks) for _ in range(self.pool.num_envs)]
            _, _, dones, _ = self.pool.step(actions)
            for i in players:
                if i not in freed and (dones[i] or self.pool.workers[i].shm.buffer.read_oracle_telemetry().all_solid_ticks == 0):
                    freed[i] = t + 1
            if len(freed) == len(players):
                break
        return len(freed), len(players), max(freed.values(), default=0)

    def shorten(self, trace: list[ActionCmd], expected: Hit) -> list[ActionCmd]:
        """
        Remove actions that are not needed, then replace the rest by waiting where that is enough.

        Some bugs only depend on time, so nothing can be removed, but most actions turn out not to matter.
        """
        deadline = time.perf_counter() + self.shorten_s
        trace = self._reduce(trace, expected, deadline - self.shorten_s / 3, lambda piece: [])
        return self._reduce(trace, expected, deadline, lambda piece: [ActionCmd(step_ticks=c.step_ticks) for c in piece])

    def _reduce(
        self,
        trace: list[ActionCmd],
        expected: Hit,
        deadline: float,
        replace: Callable[[list[ActionCmd]], list[ActionCmd]],
    ) -> list[ActionCmd]:
        """Replace ever smaller pieces while the same bug still happens. Tests many versions at once."""
        size = len(trace)
        while time.perf_counter() < deadline:
            tries = []
            for start in range(0, len(trace), size):
                version = trace[:start] + replace(trace[start : start + size]) + trace[start + size :]
                if version and version != trace:
                    tries.append(version)
            better = None
            for first in range(0, len(tries), self.pool.num_envs):
                if time.perf_counter() >= deadline:
                    break
                batch = tries[first : first + self.pool.num_envs]
                good = [
                    t[: h.step + 1]
                    for t, h in zip(batch, self.replay(batch, expected.rule, expected.same_as))
                    if h is not None
                ]
                if good:
                    better = min(good, key=lambda t: (len(t), actions_that_matter(t)))
                    break
            if better is not None:
                trace = better
                size = min(size, len(trace))
            elif size == 1:
                break
            else:
                size = max(1, size // 2)
        return trace

    def examine(
        self, finding: BugFinding, trace: Sequence[ActionCmd], start_map: str, on_stage: Callable[[str], None] = lambda _s: None
    ) -> BugReport | str:
        """Return a proven report, or the reason why this alarm is not one."""
        full = [c.clamped() for c in trace]
        if not full:
            return "it has no recording"
        expected = Hit(finding.rule_id, finding.map_stem, finding.origin_g, len(full) - 1)

        on_stage("checking")
        count, hit = self._confirmed(full, expected)
        if count < REPLAYS or hit is None:
            return f"it happened again in only {count} of {REPLAYS} replays"
        short = full[: hit.step + 1]

        severity, escape = "The player state is broken", "It happened every time."
        if finding.rule_id == CRASH:
            severity, escape = "The game stops", "There is no way to continue."
        elif finding.rule_id in ON_PLATFORMS:
            severity = "The player is moved against their will"
        elif finding.rule_id in {rule for rule, *_ in CRATES_AND_GLASS}:
            severity = "Something on the map does not work"
        elif finding.rule_id == "L1_MAP_LOOP":
            severity = "The player cannot continue"
        elif finding.rule_id == "L1_ARMED_AT_START":
            severity = "The game starts wrong"
        elif finding.rule_id == STUCK:
            on_stage("trying to escape")
            freed, players, slowest = self.try_to_escape(short)
            if players == 0:
                return "no engine reached the position again"
            decision_s = short[-1].step_ticks * short[-1].fixed_dt
            if freed == players:
                return f"every player who tried got free, the slowest after {slowest * decision_s:.1f} seconds"
            seconds = ESCAPE_DECISIONS * decision_s
            severity = "The player cannot continue" if freed == 0 else "Some players cannot get free"
            escape = f"{freed} of {players} players got free within {seconds:.0f} seconds."

        on_stage("shortening")
        short = self.shorten(short, hit)
        on_stage("checking the short version")
        count, final = self._confirmed(short, hit)
        if count < REPLAYS or final is None:
            return f"the shortened recording worked in only {count} of {REPLAYS} replays"
        return BugReport(
            rule=finding.rule_id,
            map=final.map,
            at=final.at,
            start_map=start_map,
            trace=short,
            severity=severity,
            escape=escape,
            replays=f"{count} of {REPLAYS}",
            needed_actions=actions_that_matter(short),
            original_actions=len(full),
            engine_build=self.engine_build,
            summary=finding.summary,
        )


def times_it_happens(config: EngineWorkerConfig, report: BugReport) -> int:
    """In how many of `REPLAYS` fresh replays a stored bug happens on the engine in `config`."""
    pool = EngineWorkerPool(REPLAYS, replace(config, initial_map=report.start_map))
    try:
        hits = BugLab(pool).replay([report.trace] * REPLAYS, report.rule, lambda h: report.same_bug(h.rule, h.map, h.at))
    finally:
        pool.close()
    return sum(h is not None for h in hits)
