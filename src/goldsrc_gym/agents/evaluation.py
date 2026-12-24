"""
Rank 6: Checkpoint evaluation against simple baselines.

A score alone says little, because easy rooms are solved by random input. Every policy is
therefore compared with random actions and with the best single repeated action on the same episodes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import pathlib
from typing import Any

import numpy as np

from goldsrc_gym.agents.rnd_e3b import extract_policy_feature_vector
from goldsrc_gym.agents.trainer import ACTION_PALETTE, RecurrentNumpyPpoPolicy
from goldsrc_gym.envs.single_env import GoldSrcGymEnv
from goldsrc_gym.types import Observation


@dataclass(frozen=True, slots=True)
class EvalScore:
    label: str
    episodes: int
    goals_cleared: int
    mean_reward: float
    mean_steps_to_goal: float | None

    def beats(self, other: EvalScore) -> bool:
        """More goals wins. With equally many goals, reaching them in fewer steps wins."""
        if self.goals_cleared != other.goals_cleared:
            return self.goals_cleared > other.goals_cleared
        if self.mean_steps_to_goal is None or other.mean_steps_to_goal is None:
            return False
        return self.mean_steps_to_goal < other.mean_steps_to_goal


def _score(
    label: str,
    start_episode: Callable[[int], Callable[[Observation], int]],
    *,
    gym_id: str,
    episodes: int,
    seed: int,
) -> EvalScore:
    """Play `episodes` full episodes. `start_episode(ep)` returns the function that picks actions."""
    env = GoldSrcGymEnv(gym_id=gym_id, seed=seed)
    assert env.simulator is not None
    total_reward = 0.0
    steps_to_goal: list[int] = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            choose = start_episode(ep)
            done = False
            steps = 0
            while not done:
                obs, reward, done, _ = env.step(ACTION_PALETTE[choose(obs)])
                total_reward += reward
                steps += 1
            if obs.origin_g[0] >= env.simulator.spec.goal_x_g:
                steps_to_goal.append(steps)
    finally:
        env.close()
    return EvalScore(
        label=label,
        episodes=episodes,
        goals_cleared=len(steps_to_goal),
        mean_reward=total_reward / float(max(1, episodes)),
        mean_steps_to_goal=float(np.mean(steps_to_goal)) if steps_to_goal else None,
    )


def evaluate_baselines(gym_id: str, *, episodes: int = 4, seed: int = 2026) -> tuple[EvalScore, EvalScore]:
    """Return the scores of `(random actions, best single repeated action)`."""

    def random_actions(ep: int) -> Callable[[Observation], int]:
        rng = np.random.default_rng([seed, ep])
        return lambda _obs: int(rng.integers(len(ACTION_PALETTE)))

    random_score = _score("random actions", random_actions, gym_id=gym_id, episodes=episodes, seed=seed)
    best: EvalScore | None = None
    for action in range(len(ACTION_PALETTE)):
        score = _score(
            f"always action {action}",
            lambda _ep, action=action: lambda _obs: action,
            gym_id=gym_id,
            episodes=episodes,
            seed=seed,
        )
        if best is None or score.beats(best):
            best = score
    assert best is not None
    return random_score, best


def evaluate_checkpoint(
    checkpoint_path: pathlib.Path,
    *,
    gym_id: str = "crouch_jump",
    episodes: int = 4,
    seed: int = 2026,
) -> dict[str, Any]:
    """Score a saved policy and both baselines on the same episodes."""
    policy = RecurrentNumpyPpoPolicy.load_npz(checkpoint_path)
    rng = np.random.default_rng(seed)

    def policy_actions(_ep: int) -> Callable[[Observation], int]:
        hidden = np.zeros((1, policy.hidden_dim), dtype=np.float32)

        def choose(obs: Observation) -> int:
            nonlocal hidden
            features = extract_policy_feature_vector(obs)[None, :]
            action, _, _, hidden = policy.step_batch(features, hidden, rng, greedy=True)
            return int(action[0])

        return choose

    score = _score("policy", policy_actions, gym_id=gym_id, episodes=episodes, seed=seed)
    baselines = evaluate_baselines(gym_id, episodes=episodes, seed=seed)
    return {
        "gym_id": gym_id,
        "episodes": episodes,
        "mean_reward": score.mean_reward,
        "goals_cleared": score.goals_cleared,
        "score": score,
        "baselines": baselines,
        "beats_baselines": all(score.beats(b) for b in baselines),
    }
