"""
Rank 6: PPO training on real campaign maps (needs PyTorch, `pip install "goldsrc-gym[rl]"`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import pathlib
import time
from typing import Any

import numpy as np

from goldsrc_gym.envs.campaign_env import (
    ACTION_SIZES,
    BODY_SIZE,
    BUTTONS,
    CampaignEnv,
    CampaignObs,
    EpisodeStats,
    MEMORY_SHAPE,
    VIEW_SHAPE,
)
from goldsrc_gym.types import ButtonMask

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise RuntimeError('Campaign training needs PyTorch: pip install "goldsrc-gym[rl]"') from exc


@dataclass(slots=True)
class CampaignPpoConfig:
    total_steps: int = 1_000_000
    rollout: int = 125
    epochs: int = 4
    minibatches: int = 8
    lr: float = 4e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    seed: int = 0


class CampaignPolicy(nn.Module):
    """Small network over the ray view, the memory map and the body state."""

    def __init__(self) -> None:
        super().__init__()

        def layer(m: nn.Module, gain: float = 2.0**0.5) -> nn.Module:
            nn.init.orthogonal_(m.weight, gain)
            nn.init.zeros_(m.bias)
            return m

        self.view = nn.Sequential(
            layer(nn.Conv2d(VIEW_SHAPE[0], 16, 4, stride=2, padding=1)), nn.ReLU(),
            layer(nn.Conv2d(16, 32, 3, stride=2, padding=1)), nn.ReLU(),
            nn.Flatten(), layer(nn.Linear(32 * 5 * 8, 128)), nn.ReLU(),
        )
        self.memory = nn.Sequential(
            layer(nn.Conv2d(MEMORY_SHAPE[0], 16, 3)), nn.ReLU(),
            nn.Flatten(), layer(nn.Linear(16 * 9 * 9, 64)), nn.ReLU(),
        )
        self.body = nn.Sequential(layer(nn.Linear(BODY_SIZE, 32)), nn.ReLU())
        self.trunk = nn.Sequential(layer(nn.Linear(128 + 64 + 32, 128)), nn.ReLU())
        self.actor = layer(nn.Linear(128, sum(ACTION_SIZES)), 0.01)
        self.critic = layer(nn.Linear(128, 1), 1.0)

    def forward(self, view: torch.Tensor, memory: torch.Tensor, body: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        h = self.trunk(torch.cat([self.view(view), self.memory(memory), self.body(body)], dim=-1))
        logits = [part.log_softmax(-1) for part in self.actor(h).split(ACTION_SIZES, dim=-1)]
        return logits, self.critic(h).squeeze(-1)


def _tensors(obs: CampaignObs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.from_numpy(obs.view), torch.from_numpy(obs.memory), torch.from_numpy(obs.body)


def _log_prob(logits: list[torch.Tensor], actions: torch.Tensor) -> torch.Tensor:
    return sum(lp.gather(-1, actions[:, k : k + 1]).squeeze(-1) for k, lp in enumerate(logits))


@torch.no_grad()
def _sample(policy: CampaignPolicy, obs: CampaignObs, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, value = policy(*_tensors(obs))
    actions = torch.cat([torch.multinomial(lp.exp(), 1, generator=rng) for lp in logits], dim=-1)
    return actions, _log_prob(logits, actions), value


def train_campaign(
    env: CampaignEnv,
    config: CampaignPpoConfig | None = None,
    *,
    policy: CampaignPolicy | None = None,
    on_progress: Callable[[dict[str, float]], None] | None = None,
) -> CampaignPolicy:
    cfg = config or CampaignPpoConfig()
    torch.manual_seed(cfg.seed)
    rng = torch.Generator().manual_seed(cfg.seed)
    policy = policy if policy is not None else CampaignPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)
    T, N = cfg.rollout, env.num_envs
    updates = max(1, cfg.total_steps // (T * N))
    started = time.perf_counter()
    obs = env.reset()
    seen = 0

    for update in range(updates):
        optimizer.param_groups[0]["lr"] = cfg.lr * (1.0 - update / updates)
        views, memories, bodies = [], [], []
        actions, log_probs, values = [], [], []
        rewards = torch.zeros(T, N)
        ends = torch.zeros(T, N)
        for t in range(T):
            action, log_prob, value = _sample(policy, obs, rng)
            for store, item in zip((views, memories, bodies), _tensors(obs)):
                store.append(item)
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
            obs, reward, died, time_up = env.step(action.numpy())
            rewards[t] = torch.from_numpy(reward)
            ends[t] = torch.from_numpy(died.astype(np.float32))
            if env.live is not None and env.live.stop_requested:
                return policy
            if time_up:
                # Running out of time is not a failure, so count what the last state was still worth
                with torch.no_grad():
                    rewards[t] += cfg.gamma * policy(*_tensors(obs))[1] * (1.0 - ends[t])
                ends[t] = 1.0
                obs = env.reset()

        with torch.no_grad():
            next_value = policy(*_tensors(obs))[1]
        value_t = torch.stack(values)
        advantages = torch.zeros(T, N)
        running = torch.zeros(N)
        for t in reversed(range(T)):
            alive = 1.0 - ends[t]
            delta = rewards[t] + cfg.gamma * next_value * alive - value_t[t]
            running = delta + cfg.gamma * cfg.gae_lambda * alive * running
            advantages[t] = running
            next_value = value_t[t]

        if env.live is not None:
            env.live.publish(steps=(update + 1) * T * N)
        batch = [torch.cat(x) for x in (views, memories, bodies, actions, log_probs)]
        adv = advantages.reshape(-1)
        returns = adv + value_t.reshape(-1)
        entropy_sum = 0.0
        for _ in range(cfg.epochs):
            for idx in torch.randperm(T * N, generator=rng).chunk(cfg.minibatches):
                logits, value = policy(batch[0][idx], batch[1][idx], batch[2][idx])
                ratio = (_log_prob(logits, batch[3][idx]) - batch[4][idx]).exp()
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                entropy = -sum((lp.exp() * lp).sum(-1) for lp in logits).mean()
                loss = policy_loss + 0.5 * (value - returns[idx]).pow(2).mean() - cfg.entropy * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
                entropy_sum += float(entropy.detach())

        recent = env.finished[seen:]
        if recent:
            seen = len(env.finished)
            steps = (update + 1) * T * N
            progress = {
                "steps": steps,
                "cells": float(np.mean([e.cells for e in recent])),
                "maps": float(np.mean([len(e.maps) for e in recent])),
                "deaths": float(np.mean([e.died for e in recent])),
                "entropy": entropy_sum / (cfg.epochs * cfg.minibatches),
                "steps_per_s": steps / (time.perf_counter() - started),
            }
            if env.live is not None:
                env.live.state["history"].append({k: round(v, 3) for k, v in progress.items()})
            if on_progress is not None:
                on_progress(progress)
    return policy


Chooser = Callable[[CampaignObs], np.ndarray]


def policy_player(policy: CampaignPolicy, seed: int) -> Chooser:
    rng = torch.Generator().manual_seed(seed)
    return lambda obs: _sample(policy, obs, rng)[0].numpy()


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


def play(env: CampaignEnv, choose: Chooser, *, rounds: int = 1) -> list[EpisodeStats]:
    """Play full episodes and return their statistics. Ends early when a stop was requested."""
    first = len(env.finished)
    for _ in range(rounds):
        obs, time_up = env.reset(), False
        while not time_up:
            obs, _, _, time_up = env.step(choose(obs))
            if env.live is not None and env.live.stop_requested:
                return env.finished[first:]
    return env.finished[first:]


def save_policy(policy: CampaignPolicy, path: pathlib.Path) -> pathlib.Path:
    out = pathlib.Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), out)
    return out


def load_policy(path: pathlib.Path) -> CampaignPolicy:
    policy = CampaignPolicy()
    policy.load_state_dict(torch.load(pathlib.Path(path).expanduser(), weights_only=True))
    return policy
