"""
Rank 6: One brain out of two parts: the small network that moves the bot, and the language model it thinks with.

The inner state of the language model is an input of every single decision, like the view. The connection starts at
zero, so a bot that already plays well loses nothing when the language model joins it. Training makes it grow.
Needs PyTorch, `pip install "goldsrc-gym[rl]"`.
"""

from __future__ import annotations

import math
import pathlib
import random

import numpy as np
import torch
from torch import nn

from goldsrc_gym.agents.campaign_ppo import CampaignPolicy
from goldsrc_gym.envs.campaign_env import ACTION_SIZES, FORWARD, PITCH_DEG, SIDE, YAW_DEG
from goldsrc_gym.envs.senses import Option

STATE_SIZE = 2560  # of Qwen3.5 4B
WISH_SIZE = 10
JUMP, DUCK, USE, HIT = 1, 2, 4, 5  # in campaign_env.BUTTONS
EXACTLY = 3.0


def wish_vector(option: Option | None) -> np.ndarray:
    """Where the wish is, as the body feels it: is there one, direction, height, nearness, can it be used (-1: hit it), is it seen, jump (-1: better not), duck, exactly here."""
    out = np.zeros(WISH_SIZE, dtype=np.float32)
    if option is not None:
        a = math.radians(option.angle)
        near = 1.0 / (1.0 + option.distance / 128.0)
        out[:] = (1.0, math.cos(a), math.sin(a), np.clip(option.up / 45.0, -2.0, 2.0), near, option.usable - option.hit, option.seen_now, option.jump - option.climb, option.duck, option.exact)
    return out


class OneBrain(CampaignPolicy):
    """`CampaignPolicy` with two more senses: the inner state of the language model, and what it wants."""

    def __init__(self, state_size: int = STATE_SIZE) -> None:
        super().__init__()
        # The states of two situations are very alike, so what they share is taken away first
        self.register_buffer("usual_state", torch.zeros(state_size))
        self.register_buffer("state_scale", torch.ones(1))
        self.state = nn.Sequential(nn.Linear(state_size, 64), nn.Tanh())
        self.wish = nn.Sequential(nn.Linear(WISH_SIZE, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.nerve = nn.Linear(64 + 64, 128)
        nn.init.zeros_(self.nerve.weight)
        nn.init.zeros_(self.nerve.bias)

    @property
    def has_nerve(self) -> bool:
        return bool(self.nerve.weight.detach().abs().sum() > 0)

    def get_used_to(self, states: torch.Tensor) -> None:
        """Learn once what an ordinary inner state looks like."""
        self.usual_state.copy_(states.mean(0))
        self.state_scale.copy_(((states - self.usual_state).norm(dim=-1).mean() / math.sqrt(states.shape[-1])).clamp(min=1e-6).reshape(1))

    def forward(  # type: ignore[override]
        self, view: torch.Tensor, memory: torch.Tensor, body: torch.Tensor,
        state: torch.Tensor | None = None, wish: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        h = self.trunk(torch.cat([self.view(view), self.memory(memory), self.body(body)], dim=-1))
        if state is not None and wish is not None:
            felt = self.state(((state - self.usual_state) / self.state_scale).clamp(-5.0, 5.0))
            h = h + self.nerve(torch.cat([felt, self.wish(wish)], dim=-1))
        logits = [part.log_softmax(-1) for part in self.actor(h).split(ACTION_SIZES, dim=-1)]
        return logits, self.critic(h).squeeze(-1)

    @classmethod
    def load(cls, path: pathlib.Path) -> OneBrain:
        """Reads a brain of this kind, a `CampaignPolicy` that has never met a language model, or the bot of the hunts."""
        if not path.is_file():
            raise ValueError(f"There is no brain at {path}. Let the bots hunt first, or name one with --brain")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        saved = saved.get("policy", saved)
        brain = cls(len(saved["usual_state"])) if "usual_state" in saved else cls()
        missing, unknown = brain.load_state_dict(saved, strict=False)
        new = ("usual_state", "state_scale", "state.", "wish.", "nerve.")
        if unknown or any(not name.startswith(new) for name in missing):
            raise ValueError(f"{path.name} is not a brain of this bot")
        return brain.eval()


def will(option: Option | None, strength: float) -> list[torch.Tensor]:
    """
    How much a wish should pull at each choice of the body. Only the teacher in `grow_nerve` uses it.

    It is meant to be added to the log probabilities, so the body still decides, for example to step around a crate.
    """
    pull = [torch.zeros(n) for n in ACTION_SIZES]
    if option is None or strength <= 0.0:
        return pull
    turn = max(-30.0, min(30.0, option.angle))
    look = max(-12.0, min(12.0, -option.up))  # positive pitch looks down
    pull[2] -= torch.tensor([abs(v - turn) / (5.0 if option.exact else 12.0) for v in YAW_DEG])
    pull[3] -= torch.tensor([abs(v - look) / 12.0 for v in PITCH_DEG])
    if option.usable and option.distance < 90.0 and abs(option.angle) < 30.0:
        pull[4][USE] += 2.0
    pull[4][HIT] += 2.5 * option.hit
    if option.exact:
        # No side steps, and turn first. While exploring they are a good habit, but here he would circle around a ladder
        on_course = abs(option.angle) < 35.0
        pull[0] += EXACTLY * torch.tensor([float(v == (1.0 if on_course else 0.0)) for v in FORWARD])
        pull[1] += EXACTLY * torch.tensor([float(v == 0.0) for v in SIDE])
        # Exactly one of the keys is right here, and the others would spoil a jump
        pull[4][JUMP] += 6.0 if option.jump and not option.duck else -3.0
        pull[4][JUMP | DUCK] += 6.0 if option.jump and option.duck else -3.0
        pull[4][DUCK] += 4.0 if option.duck and not option.jump else 0.0
    else:
        pull[0] += torch.tensor([v * (1.0 if abs(option.angle) < 50.0 else -0.5) for v in FORWARD])
        pull[4][JUMP] += 1.2 * option.jump
        pull[4][DUCK] += 1.2 * option.duck
    return [strength * p for p in pull]


def _any_wish(rng: random.Random) -> Option:
    keys, hands = rng.random(), rng.random()
    return Option(
        "", "", (0.0, 0.0, 0.0), rng.uniform(-180.0, 180.0), rng.gauss(0.0, 20.0), rng.expovariate(1.0 / 200.0), rng.random() < 0.7, "",
        usable=hands < 0.4, hit=hands > 0.85, jump=keys < 0.25, duck=keys > 0.85 or keys < 0.12, climb=0.25 <= keys < 0.35, exact=rng.random() < 0.5,
    )  # fmt: skip


def grow_nerve(brain: OneBrain, *, strength: float = 1.6, steps: int = 3000, batch: int = 256, seed: int = 0) -> float:
    """
    Teach the nerve what `will` does by hand, so that a wish moves the body from inside its own network.

    Nothing else in the brain changes, and without a wish it plays exactly as before. Needs no game. Returns how
    far the nerve is from the teacher in the end, as a mean error in log probabilities.
    """
    rng, dice = random.Random(seed), torch.Generator().manual_seed(seed)
    learner = [*brain.wish.parameters(), *brain.nerve.parameters()]
    optimizer = torch.optim.Adam(learner, lr=3e-3)
    speed = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, 1e-5)
    to_choices, to_worth = brain.actor.weight.detach(), brain.critic.weight.detach()
    options = [None, *(_any_wish(rng) for _ in range(20_000))]
    wishes = torch.from_numpy(np.stack([wish_vector(o) for o in options]))
    pulls = torch.stack([torch.cat(will(o, strength)) for o in options])
    # Only differences within one kind of choice matter, so take the mean away
    middle = torch.block_diag(*(torch.eye(n) - torch.full((n, n), 1.0 / n) for n in ACTION_SIZES))
    pulls = pulls @ middle
    error = torch.zeros(())
    for _ in range(steps):
        pick = torch.randint(len(options), (batch,), generator=dice)
        pick[: batch // 8] = 0  # no wish at all must stay without effect
        # The language model may say anything meanwhile: its own part of the nerve stays as it is
        shift = brain.wish(wishes[pick]) @ brain.nerve.weight[:, 64:].T + brain.nerve.bias
        error = (shift @ to_choices.T @ middle - pulls[pick]).abs().mean()
        loss = error + 0.1 * (shift @ to_worth.T).abs().mean() + 1e-4 * shift.pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        brain.nerve.weight.grad[:, :64] = 0.0
        optimizer.step()
        speed.step()
    return float(error.detach())


@torch.no_grad()
def moved_by_mind(alone: list[torch.Tensor], together: list[torch.Tensor]) -> float:
    """The share of choices that the mind changed, from 0 (none) to 1 (all), as an average over the kinds of choices."""
    return float(np.mean([0.5 * float((a.exp() - b.exp()).abs().sum(-1).mean()) for a, b in zip(alone, together)]))
