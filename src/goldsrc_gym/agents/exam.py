"""
Rank 6: The exam. How many fixed bugs do the debug bots find again when they are put back?

A bug counts as found only if one of the bots' own reports is really about it:
the old bug happened during the recording, the report happens in every replay with the bug and in none without it,
and the healthy engine's exam did not report the same place.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
import json
import math
import pathlib
import shutil
import time

from goldsrc_gym.agents.bug_hunt import HuntResult, hunt
from goldsrc_gym.agents.players import Chooser
from goldsrc_gym.envs.bug_lab import REPLAYS, times_it_happens
from goldsrc_gym.envs.bug_store import BugReport, BugStore
from goldsrc_gym.envs.old_bugs import CONTROL, MARK, OLD_BUGS, SWITCH, OldBug
from goldsrc_gym.envs.worker_pool import EngineWorkerConfig

SCHEMA = "goldsrc-gym.exam.v1"


@dataclass(slots=True)
class Answer:
    """What the bots did about one old bug."""

    name: str
    title: str
    maps: tuple[str, ...]
    happened: bool
    found: list[str] = field(default_factory=list)
    unrelated: list[str] = field(default_factory=list)
    alarms: int = 0
    problem: str | None = None

    @property
    def verdict(self) -> str:
        if self.problem is not None:
            return f"not tested: {self.problem}"
        if self.found:
            return "FOUND"
        return "missed, although it happened in front of them" if self.happened else "missed, they never came across it"


@dataclass(slots=True)
class ExamResult:
    engine: str
    rounds: int
    workers: int
    seed: int
    control: Answer
    answers: list[Answer]
    healthy_reports: list[str]
    healthy_known: list[str]
    game_hours: float
    minutes: float
    taken: float = field(default_factory=time.time)

    @property
    def score(self) -> int:
        return sum(bool(a.found) for a in self.answers)

    @property
    def valid(self) -> bool:
        """A low score only means something if the control bug was found and every bug was really tested."""
        return bool(self.control.found) and all(a.problem is None for a in (self.control, *self.answers))

    def lines(self) -> list[str]:
        out = [f"[EXAM] {a.name:<7} {a.verdict}. {a.title} ({', '.join(a.maps)})" for a in self.answers]
        out.append(f"[EXAM] Control bug: {self.control.verdict}")
        walked_past = sum(a.happened and not a.found for a in self.answers)
        never_met = sum(not a.happened and a.problem is None for a in self.answers)
        out.append(f"[EXAM] {walked_past} bugs happened in front of the bots without being noticed, {never_met} never came up")
        known = f", {len(self.healthy_known)} already confirmed by you" if self.healthy_known else ""
        out.append(f"[EXAM] Healthy engine: {len(self.healthy_reports)} to judge{known}")
        out += [f"[EXAM]   {report}" for report in self.healthy_reports]
        out.append(f"[EXAM] {self.game_hours:.1f} hours of game time in {self.minutes:.0f} minutes, engine {self.engine[:7]}")
        out.append(f"[EXAM] Score: {self.score} of {len(self.answers)}" + ("" if self.valid else ". NOT VALID, see above"))
        return out


def run_exam(
    config: EngineWorkerConfig,
    folder: pathlib.Path,
    *,
    engine: str,
    bugs: Sequence[OldBug] = OLD_BUGS,
    control: OldBug = CONTROL,
    rounds: int = 3,
    workers: int = 16,
    episode_steps: int = 750,
    seed: int = 0,
    policy: Callable[[int], Chooser] | None = None,
    judged: BugStore | None = None,
    say: Callable[[str], None] = print,
) -> ExamResult:
    """
    Let the bots hunt with each old bug in turn. Every map is always played by the same players with the same seeds,
    so the only difference between a question and the healthy engine is the old bug.

    `judged` is the user's own inbox. It is only read, to recognise real bugs of today's engine.
    """
    started = time.perf_counter()
    reports = folder / "reports"
    shutil.rmtree(reports, ignore_errors=True)
    reports.mkdir(parents=True)
    game_seconds = 0.0

    def sit(
        name: str, maps: Sequence[str], env: dict[str, str], enough: Callable[[BugReport], bool] = lambda _report: False
    ) -> tuple[BugStore, list[HuntResult]]:
        nonlocal game_seconds
        store = BugStore(reports / name)
        results = []
        for map_stem in maps:  # one by one, because the players depend on how many maps were played before
            results.append(
                hunt(
                    replace(config, env=env), [map_stem], store, seconds=math.inf, rounds=rounds, workers=workers,
                    episode_steps=episode_steps, seed=seed, policy=policy, enough=enough, say=lambda _text: None,
                )
            )
            game_seconds += results[-1].game_seconds
        return store, results

    # The healthy engine first. Its reports are false alarms, unless they are real bugs of today's engine
    all_maps = list(dict.fromkeys(m for bug in (control, *bugs) for m in bug.maps))
    healthy_env = {SWITCH: "0"}
    healthy, healthy_results = sit("healthy", all_maps, healthy_env)
    unknown, known = [], []
    for r in healthy.all():
        mine = judged.find(r.rule, r.map, r.at) if judged is not None else None
        (known if mine is not None and mine.verdict == "real" else unknown).append(f"{r.title} on {r.map} ({r.id})")
    say(f"[EXAM] Healthy engine: {len(unknown) + len(known)} reported on {len(all_maps)} maps")

    def ask(bug: OldBug) -> Answer:
        mark, replay_mark = reports / f"{bug.number}.mark", reports / f"{bug.number}.replay.mark"
        answer = Answer(bug.name, bug.title, bug.maps, happened=False)

        def is_about_it(report: BugReport) -> bool:
            replay_mark.unlink(missing_ok=True)
            with_bug = times_it_happens(replace(config, env={SWITCH: str(bug.number), MARK: str(replay_mark)}), report)
            because = (
                with_bug == REPLAYS
                and replay_mark.exists()
                and healthy.find(report.rule, report.map, report.at) is None
                and times_it_happens(replace(config, env=healthy_env), report) == 0
            )
            (answer.found if because else answer.unrelated).append(f"{report.title} on {report.map} ({report.id})")
            return because

        _, results = sit(str(bug.number), bug.maps, {SWITCH: str(bug.number), MARK: str(mark)}, is_about_it)
        failed = {m: e for r in (*healthy_results, *results) for m, e in r.failed_maps.items() if m in bug.maps}
        if failed and not answer.found:
            answer.problem = "; ".join(f"{m}: {e}" for m, e in failed.items())
        answer.happened, answer.alarms = mark.exists(), sum(r.alarms for r in results)
        say(f"[EXAM] {bug.name} {answer.verdict}")
        return answer

    checked = ask(control)
    answers = [ask(bug) for bug in bugs]
    result = ExamResult(
        engine=engine, rounds=rounds, workers=workers, seed=seed, control=checked, answers=answers,
        healthy_reports=unknown, healthy_known=known,
        game_hours=game_seconds / 3600, minutes=(time.perf_counter() - started) / 60,
    )
    payload = {"schema": SCHEMA, "score": result.score, "valid": result.valid, **asdict(result)}
    name = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(result.taken))
    (folder / "results").mkdir(exist_ok=True)
    (folder / "results" / f"{name}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return result
