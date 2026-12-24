"""Regression tests: a policy score is always shown next to simple baselines."""

from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile
import unittest

from goldsrc_gym import cli
from goldsrc_gym.agents import EvalScore, RecurrentNumpyPpoPolicy, evaluate_baselines, evaluate_checkpoint


class TestEvaluationBaselines(unittest.TestCase):
    def _policy_that_always_picks(self, action: int) -> pathlib.Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        policy = RecurrentNumpyPpoPolicy()
        policy.w_pi[:] = 0.0
        policy.b_pi[action] = 10.0
        return policy.save_npz(pathlib.Path(tmp.name) / "policy.npz")

    def test_best_single_action_is_found(self) -> None:
        random_score, best = evaluate_baselines("button_relay", episodes=3)
        self.assertEqual(best.label, "always action 2")  # the only one that walks and uses
        self.assertEqual(best.goals_cleared, 3)
        self.assertEqual(random_score.episodes, 3)
        self.assertEqual((random_score, best), evaluate_baselines("button_relay", episodes=3))

    def test_repeating_the_best_action_does_not_count_as_learning(self) -> None:
        res = evaluate_checkpoint(self._policy_that_always_picks(2), gym_id="button_relay", episodes=3)
        self.assertEqual(res["goals_cleared"], 3)
        self.assertFalse(res["beats_baselines"])

    def test_ranking(self) -> None:
        def score(goals: int, steps: float | None) -> EvalScore:
            return EvalScore("x", 10, goals, 0.0, steps)

        self.assertTrue(score(9, 80.0).beats(score(8, 20.0)))
        self.assertTrue(score(9, 20.0).beats(score(9, 80.0)))
        self.assertFalse(score(9, 80.0).beats(score(9, 80.0)))
        self.assertFalse(score(0, None).beats(score(0, None)))

    def test_eval_command_prints_both_baselines(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["eval", str(self._policy_that_always_picks(0)), "--gym", "button_relay", "--episodes", "2"])
        self.assertEqual(code, 0)
        for text in ("policy", "random actions", "always action 2", "beats both baselines: no"):
            self.assertIn(text, out.getvalue())


if __name__ == "__main__":
    unittest.main()
