"""Stage 2 of the debug bots: the exam gives a point only for a report that is really about the old bug."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import textwrap
import unittest
import unittest.mock

from goldsrc_gym import EngineWorkerConfig
from goldsrc_gym.agents.bug_hunt import hunt
from goldsrc_gym.agents.exam import ExamResult, run_exam
from goldsrc_gym.cli import main
from goldsrc_gym.envs.bug_store import BugStore
from goldsrc_gym.envs.exam_engine import build_exam_engine
from goldsrc_gym.envs.old_bugs import CONTROL, HEADER_PATH, OLD_BUGS, PROOF_START, OldBug, put_back

# Every player gets stuck after 6 decisions if bug 1 or 2 is on, and always on the map "badmap".
# Bug 3 and 4 only leave the mark that they happened. Bug 5 never happens. Bug 6 gets stuck without a mark.
ENGINE = textwrap.dedent(
    """\
    import os, sys, time
    from goldsrc_gym.protocol import NamedSharedMemorySlot
    from goldsrc_gym.types import SlotFlags

    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if "=" in a)
    bug, mark = int(os.environ["GSR_EXAM_BUG"]), os.environ.get("GSR_EXAM_MARK")
    if opts["map"] == "nomap":
        sys.exit(3)
    shm = NamedSharedMemorySlot(opts["qa-shm"], create=False)
    s = shm.buffer.slot
    s.map_stem = opts["map"].encode()
    s.hud_scope_quads_drawn = 1
    s.slot_flags = int(SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY)
    steps = solid = 0
    end = time.perf_counter() + 90.0
    while time.perf_counter() < end:
        if s.req_seq == s.ack_seq:
            time.sleep(0.0002)
            continue
        if s.reset_requested:
            steps = solid = 0
        else:
            steps += 1
            if steps >= 6 and mark and bug in (1, 2, 3, 4):
                open(mark, "a").close()
            stuck = steps >= 6 and (bug in (1, 2, 6) or opts["map"] == "badmap")
            solid = solid + s.step_ticks if stuck else 0
        s.all_solid_ticks = solid
        s.total_sim_ticks = steps * 8
        s.health = 100
        s.ack_seq = s.req_seq
    """
)
STUCK = "L1_HULL_ALL_SOLID"


def bug(number: int, map_stem: str = "goodmap") -> OldBug:
    return OldBug(number, f"Bug {number}", (map_stem,), ())


class TestExam(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        (self.dir / "engine.py").write_text(ENGINE, encoding="utf-8")

    def _exam(self, *bugs: OldBug, control: int = 1, judged: BugStore | None = None) -> ExamResult:
        script = self.dir / "engine.py"
        config = EngineWorkerConfig(custom_command=[sys.executable, str(script)], engine_binary=script, startup_timeout_s=60.0)
        return run_exam(
            config, self.dir / "exam", engine="abc", bugs=bugs, control=bug(control), rounds=1, workers=3,
            episode_steps=15, judged=judged, say=lambda _text: None,
        )

    def test_only_noticed_bugs_give_points(self) -> None:
        result = self._exam(bug(2), bug(3), bug(5))
        self.assertEqual([a.verdict.split(",")[0] for a in result.answers], ["FOUND", "missed", "missed"])
        self.assertIn("although it happened", result.answers[1].verdict)
        self.assertIn("never came across", result.answers[2].verdict)
        self.assertEqual((result.score, result.valid, result.healthy_reports), (1, True, []))
        self.assertEqual(result.lines()[-1], "[EXAM] Score: 1 of 3")
        stored = json.loads(next((self.dir / "exam" / "results").glob("*.json")).read_text(encoding="utf-8"))
        self.assertEqual((stored["score"], stored["valid"], stored["answers"][0]["name"]), (1, True, "#2"))

    def test_bug_that_the_healthy_engine_has_too_gives_no_point(self) -> None:
        result = self._exam(bug(4, "badmap"))
        self.assertTrue(result.answers[0].happened)
        self.assertEqual((result.score, len(result.answers[0].unrelated)), (0, 1))
        self.assertEqual(len(result.healthy_reports), 1, "it counts as a false alarm until it is judged")

        inbox = BugStore(self.dir / "inbox")
        report = BugStore(self.dir / "exam" / "reports" / "healthy").all()[0]
        inbox.add(report)
        inbox.judge(report.id, "real")
        again = self._exam(bug(4, "badmap"), judged=inbox)
        self.assertEqual((len(again.healthy_reports), len(again.healthy_known)), (0, 1))

    def test_report_without_the_old_bug_in_its_recording_gives_no_point(self) -> None:
        result = self._exam(bug(6))
        self.assertEqual((result.score, len(result.answers[0].unrelated)), (0, 1))

    def test_question_and_healthy_engine_get_the_same_players(self) -> None:
        with unittest.mock.patch("goldsrc_gym.agents.exam.hunt", wraps=hunt) as played:
            self._exam(bug(3, "a"), bug(4, "b"), control=2)
        games = [(call.args[1], call.kwargs["seed"], call.args[0].env["GSR_EXAM_BUG"]) for call in played.call_args_list]
        self.assertEqual([g[0] for g in games], [["goodmap"], ["a"], ["b"], ["goodmap"], ["a"], ["b"]])
        self.assertEqual([g[2] for g in games], ["0", "0", "0", "2", "3", "4"])
        self.assertEqual({g[1] for g in games}, {0})

    def test_exam_is_not_valid_if_the_control_bug_is_missed(self) -> None:
        result = self._exam(bug(2), control=5)
        self.assertEqual((result.score, result.valid), (1, False))
        self.assertIn("NOT VALID", result.lines()[-1])

    def test_exam_is_not_valid_if_a_map_does_not_run(self) -> None:
        result = self._exam(bug(3, "nomap"))
        self.assertFalse(result.valid)
        self.assertIn("not tested", result.answers[0].verdict)

    def test_command_runs_the_exam_and_prints_the_score(self) -> None:
        result = self._exam(bug(2))
        out = io.StringIO()
        with (
            unittest.mock.patch("goldsrc_gym.cli.build_exam_engine", return_value=(self.dir / "engine.py", "abc")) as build,
            unittest.mock.patch("goldsrc_gym.cli.run_exam", return_value=result) as run,
            contextlib.redirect_stdout(out),
        ):
            code = main(["exam", "--engine-src", str(self.dir), "--game-dir", str(self.dir), "--rounds", "2"])
        self.assertEqual((code, build.call_count, run.call_args.kwargs["rounds"]), (0, 1, 2))
        self.assertIn("[EXAM] Score: 1 of 1", out.getvalue())


class TestOldBugs(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = pathlib.Path(tmp.name)
        self.files: dict[str, str] = {}
        for edit in [*(e for b in (CONTROL, *OLD_BUGS) for e in b.edits), *PROOF_START]:
            self.files[edit.file] = self.files.get(edit.file, '#include "x_internal.hpp"\n') + edit.old + "// between\n"
        for name, text in self.files.items():
            (self.source / name).parent.mkdir(parents=True, exist_ok=True)
            (self.source / name).write_text(text, encoding="utf-8")

    def test_every_old_bug_gets_its_own_switch(self) -> None:
        put_back(self.source)
        code = "".join((self.source / name).read_text(encoding="utf-8") for name in self.files)
        self.assertTrue((self.source / HEADER_PATH).is_file())
        numbers = [b.number for b in (CONTROL, *OLD_BUGS)]
        self.assertEqual(len(numbers), len(set(numbers)))
        self.assertEqual(len({b.name for b in OLD_BUGS}), 10)
        for number in numbers:
            self.assertTrue(f"exam::on({number})" in code or f"? {number} :" in code, f"bug {number} has no switch")

    def test_changed_engine_code_stops_the_build_and_changes_nothing(self) -> None:
        last = OLD_BUGS[0].edits[0]
        (self.source / last.file).write_text("// the engine was rewritten here\n", encoding="utf-8")
        before = {name: (self.source / name).read_bytes() for name in self.files}
        with self.assertRaisesRegex(ValueError, f"Bug {OLD_BUGS[0].name} no longer fits"):
            put_back(self.source)
        self.assertEqual({name: (self.source / name).read_bytes() for name in self.files}, before)

    def test_needs_a_git_copy_of_the_engine(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "not a git copy|needs `"):
            build_exam_engine(self.source, self.source / "out", say=lambda _text: None)


if __name__ == "__main__":
    unittest.main()
