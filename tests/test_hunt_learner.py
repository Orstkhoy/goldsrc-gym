"""The bot that learns from every hunt. Tested with stand-in engines that need no game files."""

from __future__ import annotations

import pathlib
import tempfile
import unittest
import unittest.mock

import numpy as np

from goldsrc_gym import EngineWorkerConfig, EngineWorkerPool
from goldsrc_gym.agents import is_torch_available
from goldsrc_gym.agents.bug_hunt import hunt
from goldsrc_gym.agents.players import play, random_player
from goldsrc_gym.envs.bug_store import BugStore
from goldsrc_gym.envs.campaign_env import ACTION_SIZES, CampaignEnv, CampaignObs

import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_bug_reports import WithFaultyEngine  # noqa: E402
from test_campaign_env import AHEAD, FLAT_WORLD, RIGHT, STAY  # noqa: E402


class Notes:
    """A learner that only writes down what the hunt tells it."""

    def __init__(self) -> None:
        self.seats: list[tuple[int, int]] = []
        self.outcomes = 0
        self.lessons: list[tuple[int, list[int]]] = []

    def take_seats(self, first: int, step: int):  # noqa: ANN201
        self.seats.append((first, step))
        return lambda obs: np.zeros((len(obs.body), len(ACTION_SIZES)), dtype=np.int64)

    def saw(self, rewards: np.ndarray, died: np.ndarray) -> None:
        assert len(rewards) == len(died)
        self.outcomes += 1

    def learn(self, last: CampaignObs, *, broken_engines=()) -> bool:  # noqa: ANN001
        self.lessons.append((self.outcomes, list(broken_engines)))
        return True


class TestHuntWithLearner(WithFaultyEngine):
    def test_every_round_ends_with_a_lesson(self) -> None:
        notes = Notes()
        result = hunt(
            self._config(), ["testmap"], BugStore(self.dir / "bugs"), seconds=60.0, rounds=2, workers=6, episode_steps=8,
            learner=notes, say=lambda _: None,
        )
        self.assertEqual(notes.seats, [(2, 3), (2, 3)], "every third engine, after the script and random input")
        self.assertEqual([n for n, _ in notes.lessons], [8, 16], "it sees the outcome of every decision")
        self.assertEqual({k: len(v) for k, v in result.places.items()}, {"script": 2, "random": 2, "learner": 2})

    def test_failed_map_gives_no_lesson(self) -> None:
        notes = Notes()
        config = EngineWorkerConfig(custom_command=[sys.executable, "-c", "raise SystemExit(3)"], engine_binary=self.dir / "engine.py")
        hunt(config, ["badmap"], BugStore(self.dir / "bugs"), seconds=1.0, rounds=1, workers=3, learner=notes, say=lambda _: None)
        self.assertEqual(notes.lessons, [])


class WithFlatWorld(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        (self.dir / "engine.py").write_text(FLAT_WORLD, encoding="utf-8")

    def _env(self, num_envs: int, episode_steps: int) -> CampaignEnv:
        config = EngineWorkerConfig(custom_command=[sys.executable, str(self.dir / "engine.py")])
        env = CampaignEnv(EngineWorkerPool(num_envs, config), episode_steps=episode_steps, step_ticks=4)
        self.addCleanup(env.close)
        return env


class TestPlaces(WithFlatWorld):
    def test_places_count_once_over_all_lives(self) -> None:
        env = self._env(2, 100)
        env.reset()
        for _ in range(8):  # the first player walks into its death again and again, the second one waits
            env.step(np.array([RIGHT, STAY]))
        before = env.places_per_engine()
        self.assertGreater(before[0], 1)
        self.assertEqual(before[1], 1)
        for _ in range(16):
            env.step(np.array([RIGHT, STAY]))
        self.assertEqual(env.places_per_engine(), before, "the same way after a death finds nothing new")
        env.step(np.array([AHEAD, AHEAD]))
        self.assertEqual(env.places_per_engine()[1], 2)


@unittest.skipUnless(is_torch_available(), "needs PyTorch")
class TestHuntLearner(WithFlatWorld):
    def _learner(self, **options: object):  # noqa: ANN202
        from goldsrc_gym.agents.hunt_learner import HuntLearner

        return HuntLearner(self.dir / "hunter.pt", **options)  # type: ignore[arg-type]

    @staticmethod
    def _round(env: CampaignEnv, learner, first: int = 0, step: int = 1) -> float:  # noqa: ANN001
        last: list[CampaignObs] = []

        def on_step(obs: CampaignObs, rewards: np.ndarray, died: np.ndarray) -> None:
            last[:] = [obs]
            learner.saw(rewards, died)

        play(env, learner.take_seats(first, step), on_step=on_step)
        learner.learn(last[0])
        return float(np.mean(env.places_per_engine()[first::step] or [0]))

    def test_gets_better_from_hunt_to_hunt(self) -> None:
        from goldsrc_gym.agents.campaign_ppo import CampaignPpoConfig

        env = self._env(6, 50)
        config = CampaignPpoConfig(lr=1e-3, minibatches=4)
        first = np.mean([self._round(env, self._learner(config=config)) for _ in range(3)])
        for _ in range(4):  # four hunts, each one a new program that only knows the file
            learner = self._learner(config=config)
            for _ in range(8):
                self._round(env, learner)
        self.assertEqual(self._learner().rounds, 35)
        last = np.mean([self._round(env, self._learner(config=config)) for _ in range(3)])
        self.assertGreater(last, first * 1.3)

    def test_file_brings_back_everything(self) -> None:
        import torch

        env = self._env(4, 80)
        learner = self._learner()
        self._round(env, learner)
        again = self._learner()
        self.assertEqual((again.rounds, again.decisions), (1, 320))
        for name, value in learner.policy.state_dict().items():
            self.assertTrue(torch.equal(value, again.policy.state_dict()[name]), name)
        steps = [int(s["step"]) for s in again.optimizer.state_dict()["state"].values()]
        self.assertTrue(steps and min(steps) == 32, "the optimizer goes on where it was")
        self.assertFalse((self.dir / "hunter.tmp").exists())

        from goldsrc_gym.agents.campaign_ppo import load_policy, policy_player

        choices = policy_player(load_policy(self.dir / "hunter.pt"), 0)(env.reset())
        self.assertEqual(choices.shape, (4, len(ACTION_SIZES)), "the exam can use the same file")

    def test_only_its_own_engines_count(self) -> None:
        env = self._env(5, 300)
        learner = self._learner()
        last: list[CampaignObs] = []

        def on_step(obs: CampaignObs, rewards: np.ndarray, died: np.ndarray) -> None:
            last[:] = [obs]
            learner.saw(rewards, died)

        play(env, learner.take_seats(1, 3), on_step=on_step)  # engines 1 and 4
        self.assertTrue(learner.learn(last[0], broken_engines=[4]))
        self.assertEqual(learner.decisions, 300)

    def test_too_little_play_changes_nothing(self) -> None:
        learner = self._learner()
        self._round(self._env(1, 5), learner)
        self.assertEqual((learner.rounds, (self.dir / "hunter.pt").exists()), (0, False))
        self._round(self._env(1, 5), learner, first=2, step=3)  # fewer engines than kinds of players

    def test_broken_numbers_are_never_saved(self) -> None:
        import torch

        env = self._env(4, 80)
        learner = self._learner()
        self._round(env, learner)
        good = {k: v.clone() for k, v in learner.policy.state_dict().items()}

        def ruin(policy, *_args) -> float:  # noqa: ANN001
            with torch.no_grad():
                next(policy.parameters()).fill_(float("nan"))
            return 0.0

        with unittest.mock.patch("goldsrc_gym.agents.hunt_learner.improve", ruin):
            self._round(env, learner)
        self.assertEqual(learner.rounds, 1)
        self.assertTrue(all(torch.equal(good[k], v) for k, v in learner.policy.state_dict().items()))
        self.assertEqual(self._learner().rounds, 1)

    def test_unreadable_file_is_kept_aside(self) -> None:
        (self.dir / "hunter.pt").write_bytes(b"not a policy")
        learner = self._learner()
        self.assertEqual(learner.rounds, 0)
        self.assertIn("learning starts anew", str(learner.problem))
        self.assertEqual((self.dir / "hunter.broken.pt").read_bytes(), b"not a policy")

    def test_can_start_from_a_trained_policy(self) -> None:
        import torch
        from goldsrc_gym.agents.campaign_ppo import CampaignPolicy

        trained, learner = CampaignPolicy(), self._learner()
        learner.start_from(trained)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(trained.parameters(), learner.policy.parameters())))

    def test_says_how_far_everybody_got(self) -> None:
        learner = self._learner()
        first = learner.end_of_hunt({"script": [100.0, 100.0], "random": [50.0, 50.0], "learner": [60.0, 60.0]})
        self.assertIn("60 places per round, the script 100, random input 50", first)
        self.assertIn("60% of the script", first)
        self.assertNotIn("before", first)
        second = learner.end_of_hunt({"script": [100.0], "random": [50.0], "learner": [110.0]})
        self.assertIn("110% of the script, after 60% in the hunt before", second)
        self.assertEqual(len(learner.history_path.read_text(encoding="utf-8").splitlines()), 2)
        self.assertIn("0 rounds", learner.end_of_hunt({}))


class TestRandomPlayerStaysTheYardstick(WithFlatWorld):
    def test_other_players_do_not_change(self) -> None:
        env = self._env(3, 5)
        runs = [play(env, random_player(3)) and env.places_per_engine() for _ in range(2)]
        self.assertEqual(runs[0], runs[1])


if __name__ == "__main__":
    unittest.main()
