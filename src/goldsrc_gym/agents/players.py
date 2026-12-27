"""
Rank 6: Players that need no training, and playing whole episodes with any player.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np

from goldsrc_gym.envs.campaign_env import ACTION_SIZES, BUTTONS, VIEW_SHAPE, CampaignEnv, CampaignObs, EpisodeStats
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


# What a hand can do with a crate, a button or a wheel: walk forward or back, a button, and for how many decisions
FORWARD, BACK, USE, HIT = 1, 2, BUTTONS.index(int(ButtonMask.USE)), BUTTONS.index(int(ButtonMask.ATTACK1))
HANDLING = ((BACK, USE, 8), (FORWARD, 0, 16), (0, USE, 25), (0, HIT, 8))
SEES_THINGS_UNITS = 512.0
ARM_UNITS = 38.0  # from the eyes. The player is 16 units thick, and pulling a crate works over 24
MOST_DECISIONS_TO_REACH_IT = 80
DECISIONS_WITHOUT_INTEREST = 60


@dataclass(slots=True)
class _Hands:
    todo: list[int] = field(default_factory=list)  # entries of `HANDLING` that are left for this thing
    now: tuple[int, int, int] = (0, 0, 0)  # the entry in progress, with the decisions that are left
    walked: int = 0
    bored: int = 0


def curious_player(seed: int) -> Chooser:
    """Explores like the scripted player, but walks up to crates, buttons, wheels and doors and pulls, pushes, holds and hits them."""
    rng = np.random.default_rng(seed)
    explore = scripted_player(seed)
    hands: list[_Hands] = []
    middle_row, middle_column = (VIEW_SHAPE[1] - 1) / 2, (VIEW_SHAPE[2] - 1) / 2

    def handle(h: _Hands, view: np.ndarray, out: np.ndarray) -> None:
        walk, button, left = h.now
        if left > 0:
            h.now = (walk, button, left - 1)
            out[:] = (walk, 0, 0, 0, button)
            return
        if h.bored > 0:
            h.bored -= 1
            return
        units = np.where(view[2] > 0, 16.0 * np.expm1(view[0] * np.log1p(256.0)), np.inf)
        row, column = np.unravel_index(int(np.argmin(units)), units.shape)
        if units[row, column] > SEES_THINGS_UNITS:
            return
        h.walked += 1
        if h.walked > MOST_DECISIONS_TO_REACH_IT:
            h.todo, h.walked, h.bored = [], 0, DECISIONS_WITHOUT_INTEREST
            return
        # Turn towards it first, so the hand reaches what the player looks at
        aside, below = column - middle_column, row - middle_row
        yaw = 0 if abs(aside) < 2 else (3 if abs(aside) > 10 else 1) + (1 if aside > 0 else 0)
        pitch = 0 if abs(below) < 3 else (1 if below > 0 else 2)
        near = units[row, column] <= ARM_UNITS
        out[:] = (0 if near or abs(aside) > 10 else FORWARD, 0, yaw, pitch, 0)
        if near and yaw == 0:
            if not h.todo:
                h.todo = [int(k) for k in rng.permutation(len(HANDLING))]
            h.now, h.walked = HANDLING[h.todo.pop()], 0
            if not h.todo:
                h.bored = DECISIONS_WITHOUT_INTEREST

    def choose(obs: CampaignObs) -> np.ndarray:
        out = explore(obs)
        hands.extend(_Hands() for _ in range(len(out) - len(hands)))
        for i, h in enumerate(hands[: len(out)]):
            handle(h, obs.view[i], out[i])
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
