"""
Rank 6: Players that need no training, and playing whole episodes with any player.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import time
from typing import Any

import numpy as np

from goldsrc_gym.envs.campaign_env import ACTION_SIZES, BUTTONS, CampaignEnv, CampaignObs, EpisodeStats
from goldsrc_gym.types import ButtonMask

Chooser = Callable[[CampaignObs], np.ndarray]


def mixed_player(players: Sequence[Chooser]) -> Chooser:
    """Give each engine one of the players in turn, because different players find different bugs."""

    def choose(obs: CampaignObs) -> np.ndarray:
        out = np.array(players[0](obs))
        for k, player in enumerate(players[1:], start=1):
            out[k :: len(players)] = player(obs)[k :: len(players)]
        return out

    return choose


def random_player(seed: int, hold: int = 4) -> Chooser:
    """Random choices, each held for a moment, which gets much further than changing every decision."""
    rng = np.random.default_rng(seed)
    state: dict[str, Any] = {"t": 0, "choice": None}

    def choose(obs: CampaignObs) -> np.ndarray:
        if state["t"] % hold == 0:
            state["choice"] = np.stack([rng.integers(k, size=len(obs.body)) for k in ACTION_SIZES], axis=-1)
        state["t"] += 1
        return state["choice"]

    return choose


def scripted_player(seed: int) -> Chooser:
    """Runs forward, turns to the more open side at walls, and presses use now and then. Never learns."""
    rng = np.random.default_rng(seed)

    def choose(obs: CampaignObs) -> np.ndarray:
        out = np.zeros((len(obs.body), len(ACTION_SIZES)), dtype=np.int64)
        depth = obs.view[:, 0, 6:12]
        for i, d in enumerate(depth):
            left, middle, right = float(d[:, :10].mean()), float(d[:, 12:20].min()), float(d[:, 22:].mean())
            out[i, 0] = 1
            if middle < 0.35:  # closer than about 80 units
                out[i, 2] = 3 if left > right else 4
            elif rng.random() < 0.15:
                out[i, 2] = int(rng.integers(1, 5))
            out[i, 4] = BUTTONS.index(int(ButtonMask.USE)) if rng.random() < 0.1 else (1 if rng.random() < 0.05 else 0)
        return out

    return choose


def play(
    env: CampaignEnv,
    choose: Chooser,
    *,
    rounds: int = 1,
    seconds: float = math.inf,
    on_step: Callable[[CampaignObs, np.ndarray, np.ndarray], None] = lambda _obs, _rewards, _died: None,
) -> list[EpisodeStats]:
    """Play full episodes and return their statistics. Ends early after `seconds`, or when a stop was requested."""
    first = len(env.finished)
    deadline = time.perf_counter() + seconds
    for _ in range(rounds):
        obs, time_up = env.reset(), False
        while not time_up:
            obs, rewards, died, time_up = env.step(choose(obs))
            on_step(obs, rewards, died)
            if time.perf_counter() >= deadline or (env.live is not None and env.live.stop_requested):
                return env.finished[first:]
    return env.finished[first:]
