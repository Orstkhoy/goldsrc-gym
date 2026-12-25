"""
Rank 6: PPO training on real campaign maps (needs PyTorch, `pip install "goldsrc-gym[rl]"`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import pathlib
import time

import numpy as np

from goldsrc_gym.agents.players import Chooser
from goldsrc_gym.envs.campaign_env import (
    ACTION_SIZES,
    BODY_SIZE,
    CampaignEnv,
    CampaignObs,
    MEMORY_SHAPE,
    VIEW_SHAPE,
)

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


Seen = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def look_at(obs: CampaignObs, players: slice | list[int] = slice(None)) -> Seen:
    return torch.from_numpy(obs.view[players]), torch.from_numpy(obs.memory[players]), torch.from_numpy(obs.body[players])


def _log_prob(logits: list[torch.Tensor], actions: torch.Tensor) -> torch.Tensor:
    return sum(lp.gather(-1, actions[:, k : k + 1]).squeeze(-1) for k, lp in enumerate(logits))


@torch.no_grad()
def sample(policy: CampaignPolicy, seen: Seen, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, value = policy(*seen)
    actions = torch.cat([torch.multinomial(lp.exp(), 1, generator=rng) for lp in logits], dim=-1)
    return actions, _log_prob(logits, actions), value


class Rollout:
    """What some players saw, did and got, decision by decision. The material for one `improve()`."""

    def __init__(self) -> None:
        self._seen: list[Seen] = []
        self._actions: list[torch.Tensor] = []
        self._log_probs: list[torch.Tensor] = []
        self._values: list[torch.Tensor] = []
        self._rewards: list[torch.Tensor] = []
        self._ends: list[torch.Tensor] = []

    @property
    def decisions(self) -> int:
        return sum(len(r) for r in self._rewards)

    def decide(self, seen: Seen, actions: torch.Tensor, log_probs: torch.Tensor, values: torch.Tensor) -> None:
        # A decision without an outcome, for example because the map failed, does not count
        for items in (self._seen, self._actions, self._log_probs, self._values):
            del items[len(self._rewards) :]
        self._seen.append(seen)
        self._actions.append(actions)
        self._log_probs.append(log_probs)
        self._values.append(values)

    def outcome(self, rewards: np.ndarray, died: np.ndarray) -> None:
        self._rewards.append(torch.from_numpy(np.array(rewards, dtype=np.float32)))
        self._ends.append(torch.from_numpy(np.array(died, dtype=np.float32)))

    def time_up(self, still_worth: torch.Tensor, gamma: float) -> None:
        """The episode ended by the clock. That is not a failure, so count what the last state was still worth."""
        self._rewards[-1] += gamma * still_worth * (1.0 - self._ends[-1])
        self._ends[-1] = torch.ones_like(self._ends[-1])

    def keep_players(self, players: list[int]) -> None:
        self._seen = [(v[players], m[players], b[players]) for v, m, b in self._seen]
        for name in ("_actions", "_log_probs", "_values", "_rewards", "_ends"):
            setattr(self, name, [x[players] for x in getattr(self, name)])

    def finish(self, next_value: torch.Tensor, gamma: float, gae_lambda: float) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Return `(views, memories, bodies, actions, log_probs)`, the advantages and the returns, one row per decision."""
        steps = len(self._rewards)
        advantages: list[torch.Tensor] = [next_value] * steps
        running = torch.zeros_like(next_value)
        for t in reversed(range(steps)):
            alive = 1.0 - self._ends[t]
            delta = self._rewards[t] + gamma * next_value * alive - self._values[t]
            running = delta + gamma * gae_lambda * alive * running
            advantages[t] = running
            next_value = self._values[t]
        batch = [torch.cat(x[:steps]) for x in (*(list(c) for c in zip(*self._seen)), self._actions, self._log_probs)]
        adv = torch.cat(advantages)
        return batch, adv, adv + torch.cat(self._values[:steps])


def improve(
    policy: CampaignPolicy, optimizer: torch.optim.Optimizer, rollout: Rollout, next_value: torch.Tensor,
    cfg: CampaignPpoConfig, rng: torch.Generator,
) -> float:
    """One PPO update. `next_value` is what the state after the last decision is worth. Returns the mean entropy."""
    batch, adv, returns = rollout.finish(next_value, cfg.gamma, cfg.gae_lambda)
    entropy_sum = 0.0
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(adv), generator=rng).chunk(cfg.minibatches):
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
    return entropy_sum / (cfg.epochs * cfg.minibatches)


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
        rollout = Rollout()
        for _ in range(T):
            looked = look_at(obs)
            action, log_prob, value = sample(policy, looked, rng)
            rollout.decide(looked, action, log_prob, value)
            obs, reward, died, time_up = env.step(action.numpy())
            rollout.outcome(reward, died)
            if env.live is not None and env.live.stop_requested:
                return policy
            if time_up:
                with torch.no_grad():
                    rollout.time_up(policy(*look_at(obs))[1], cfg.gamma)
                obs = env.reset()

        with torch.no_grad():
            next_value = policy(*look_at(obs))[1]
        if env.live is not None:
            env.live.publish(steps=(update + 1) * T * N)
        entropy = improve(policy, optimizer, rollout, next_value, cfg, rng)

        recent = env.finished[seen:]
        if recent:
            seen = len(env.finished)
            steps = (update + 1) * T * N
            progress = {
                "steps": steps,
                "cells": float(np.mean([e.cells for e in recent])),
                "maps": float(np.mean([len(e.maps) for e in recent])),
                "deaths": float(np.mean([e.died for e in recent])),
                "entropy": entropy,
                "steps_per_s": steps / (time.perf_counter() - started),
            }
            if env.live is not None:
                env.live.state["history"].append({k: round(v, 3) for k, v in progress.items()})
            if on_progress is not None:
                on_progress(progress)
    return policy


def policy_player(policy: CampaignPolicy, seed: int) -> Chooser:
    rng = torch.Generator().manual_seed(seed)
    return lambda obs: sample(policy, look_at(obs), rng)[0].numpy()


def save_policy(policy: CampaignPolicy, path: pathlib.Path) -> pathlib.Path:
    out = pathlib.Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), out)
    return out


def load_policy(path: pathlib.Path) -> CampaignPolicy:
    """Read a policy from `goldsrc-gym campaign`, or the bot that learns in the hunts."""
    state = torch.load(pathlib.Path(path).expanduser(), weights_only=True)
    policy = CampaignPolicy()
    policy.load_state_dict(state["policy"] if "policy" in state else state)
    return policy
