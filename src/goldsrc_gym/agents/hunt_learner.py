"""
Rank 6: The bot that learns from every hunt (needs PyTorch, `pip install "goldsrc-gym[rl]"`).

It plays on some engines of every round, next to the script and random input, which never learn. After each round it
trains on what it just did and is saved, so the next round and the next hunt start with everything it knows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import json
import os
import pathlib
import pickle
import time

import numpy as np
import torch

from goldsrc_gym.agents.campaign_ppo import CampaignPolicy, CampaignPpoConfig, Rollout, improve, look_at, sample
from goldsrc_gym.agents.players import Chooser
from goldsrc_gym.envs.campaign_env import ACTION_SIZES, CampaignObs

SCHEMA = "goldsrc-gym.hunter.v1"
MIN_DECISIONS = 256  # less than this from one round teaches nothing useful


def default_hunter_path() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym" / "hunter.pt"


class HuntLearner:
    """Use it for one hunt at a time: `take_seats()`, then `saw()` after every decision, then `learn()`."""

    def __init__(self, path: pathlib.Path | None = None, *, seed: int = 0, config: CampaignPpoConfig | None = None) -> None:
        self.path = path or default_hunter_path()
        self.config = config or CampaignPpoConfig(lr=3e-4)
        self.policy = CampaignPolicy()
        self.rounds = 0
        self.decisions = 0
        self.problem: str | None = None
        if self.path.is_file():
            try:
                state = torch.load(self.path, weights_only=True)
                if state.get("schema") != SCHEMA:
                    raise ValueError("not a hunter file")
                self.policy.load_state_dict(state["policy"])
                self.rounds, self.decisions = int(state["rounds"]), int(state["decisions"])
            except (RuntimeError, KeyError, ValueError, AttributeError, EOFError, pickle.UnpicklingError) as exc:
                # Keep the file for a look, but never let it stop a hunt
                broken = self.path.with_suffix(".broken.pt")
                os.replace(self.path, broken)
                self.problem = f"{self.path.name} could not be read ({type(exc).__name__}). It is now {broken.name}, and learning starts anew"
                self.policy, self.rounds, self.decisions = CampaignPolicy(), 0, 0
                state = None
        else:
            state = None
        self.optimizer = self._new_optimizer()
        if state is not None and "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        # A different stream in every round, also after a restart
        self._rng = torch.Generator().manual_seed(seed * 1_000_003 + self.rounds)
        self._seats = slice(0, None)
        self._rollout = Rollout()

    def _new_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.policy.parameters(), lr=self.config.lr, eps=1e-5)

    def start_from(self, policy: CampaignPolicy) -> None:
        """Begin with a policy from `goldsrc-gym campaign`. Only sensible before the first round."""
        self.policy.load_state_dict(policy.state_dict())
        self.optimizer = self._new_optimizer()

    def take_seats(self, first: int, step: int) -> Chooser:
        """Play a new round on the engines `first`, `first + step`, and so on."""
        self._seats = slice(first, None, step)
        self._rollout = Rollout()

        def choose(obs: CampaignObs) -> np.ndarray:
            out = np.zeros((len(obs.body), len(ACTION_SIZES)), dtype=np.int64)
            seen = look_at(obs, self._seats)
            if len(seen[0]) == 0:  # fewer engines than kinds of players
                return out
            actions, log_probs, values = sample(self.policy, seen, self._rng)
            self._rollout.decide(seen, actions, log_probs, values)
            out[self._seats] = actions.numpy()
            return out

        return choose

    def saw(self, rewards: np.ndarray, died: np.ndarray) -> None:
        """What came of the last decision."""
        if len(rewards[self._seats]) > 0:
            self._rollout.outcome(rewards[self._seats], died[self._seats])

    def learn(self, last: CampaignObs, *, broken_engines: Sequence[int] = ()) -> bool:
        """Train on the round that just ended and save. Returns whether there was enough to learn from."""
        rollout, self._rollout = self._rollout, Rollout()
        engines = list(range(len(last.body)))[self._seats]
        rollout.keep_players([k for k, engine in enumerate(engines) if engine not in broken_engines])
        if rollout.decisions < MIN_DECISIONS:
            return False
        seats = [e for e in engines if e not in broken_engines]
        with torch.no_grad():
            still_worth = self.policy(*look_at(last, seats))[1]
        before = copy.deepcopy(self.policy.state_dict())
        improve(self.policy, self.optimizer, rollout, still_worth, self.config, self._rng)
        if not all(bool(torch.isfinite(p).all()) for p in self.policy.parameters()):
            self.policy.load_state_dict(before)
            self.optimizer = self._new_optimizer()
            return False
        self.rounds += 1
        self.decisions += rollout.decisions
        self.save()
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        torch.save(
            {
                "schema": SCHEMA, "policy": self.policy.state_dict(), "optimizer": self.optimizer.state_dict(),
                "rounds": self.rounds, "decisions": self.decisions,
            },
            tmp,
        )
        for attempt in range(20):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:  # Windows: somebody reads the file right now
                if attempt == 19:
                    raise
                time.sleep(0.01)

    @property
    def history_path(self) -> pathlib.Path:
        return self.path.with_name(f"{self.path.stem}-history.jsonl")

    def end_of_hunt(self, places: Mapping[str, Sequence[float]]) -> str:
        """Note how far everybody got in this hunt, and say in one sentence whether learning helps."""
        mean = {name: float(np.mean(found)) for name, found in places.items() if len(found) > 0}
        if "learner" not in mean or "script" not in mean:
            return f"The learning bot has trained on {self.rounds} rounds so far"
        ratio = mean["learner"] / max(mean["script"], 1.0)
        previous = self._last_ratio()
        entry = {
            "time": round(time.time()), "rounds": self.rounds, "decisions": self.decisions, "maps": len(places["learner"]),
            "places": {k: round(v, 1) for k, v in mean.items()}, "of_script": round(ratio, 3),
        }
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        others = f"the script {mean['script']:.0f}" + (f", random input {mean['random']:.0f}" if "random" in mean else "")
        text = (
            f"The learning bot found {mean['learner']:.0f} places per round, {others}. "
            f"That is {ratio:.0%} of the script"
        )
        return text + (f", after {previous:.0%} in the hunt before" if previous is not None else "")

    def _last_ratio(self) -> float | None:
        try:
            lines = self.history_path.read_text(encoding="utf-8").splitlines()
            return float(json.loads(lines[-1])["of_script"]) if lines else None
        except (OSError, ValueError, KeyError, TypeError):
            return None
