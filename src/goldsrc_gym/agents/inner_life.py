"""
Rank 6: What the learning bot wants, notices and remembers between two thoughts.

Time is game time, counted in decisions, so a wish lasts equally long in real time and in a fast training.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math

import numpy as np

from goldsrc_gym.envs.campaign_env import CELL_UNITS
from goldsrc_gym.envs.map_things import Thing
from goldsrc_gym.envs.senses import REACH_UNITS, Option, Senses, is_usable, wrap
from goldsrc_gym.types import Observation

DECISION_S = 0.08
PATIENCE_S = 14.0  # then a wish that was not reached is given up
STICK_S = 4.0  # he does not change his mind before that, or he would only turn around in circles
WAY_S = 2.5  # a way is only a direction, so it is soon done

Places = Mapping[tuple[str, int, int, int], int]


@dataclass(slots=True)
class Wish:
    option: Option
    since: float


class InnerLife:
    """One for every player."""

    def __init__(self, things: Callable[[str], list[Thing]], *, tell: Callable[[str], None] = lambda _text: None) -> None:
        self.senses = Senses(things)
        self.tell = tell
        self.wish: Wish | None = None
        self.clock = 0.0
        self.places = 0
        self.counts = {"wishes": 0, "reached": 0, "gave_up": 0, "deaths": 0}
        self._last_new = 0.0

    def event(self, text: str) -> None:
        self.senses.events.append(text)
        self.tell(text)

    def wake_up(self, stem: str) -> None:
        self.wish, self.places, self._last_new = None, 0, self.clock
        self.senses.new_life()
        self.senses.events.clear()
        self.event(f"I woke up on {stem}.")

    def died(self) -> None:
        self.counts["deaths"] += 1
        self.wish, self.places, self._last_new = None, 0, self.clock
        self.senses.new_life()
        self.event("I died and started again.")

    def notice(self, obs: Observation, stem: str, visited: Places, *, pressed_use: bool) -> None:
        """Call it once before every decision."""
        self.clock += DECISION_S
        if self.senses.stem and stem != self.senses.stem:
            self.wish = None
            self.event(f"I came to {stem}.")
        if len(visited) != self.places:
            self.places, self._last_new = len(visited), self.clock

        def been(x: float, y: float, z: float) -> bool:
            a, b, c = (int(math.floor(v / CELL_UNITS)) for v in (x, y, z))
            return any((stem, a, b, c + dz) in visited for dz in (-1, 0, 1))

        self.senses.look(obs, stem, been)
        if self.wish is not None:
            self._follow(self.wish, obs, pressed_use)

    def _follow(self, wish: Wish, obs: Observation, pressed_use: bool) -> None:
        waited, name = self.clock - wish.since, wish.option.id
        if wish.option.word == "way":  # its name means another place a moment later, so keep the place
            x, y = wish.option.at[0] - float(obs.origin_g[0]), wish.option.at[1] - float(obs.origin_g[1])
            wish.option.angle = wrap(math.degrees(math.atan2(y, x)) - float(obs.view_angles_deg[0]))
            wish.option.distance = math.hypot(x, y)
            if waited > WAY_S:
                self.wish = None
            return
        now = next((o for o in self.senses.options if o.id == name), None)
        if now is None:
            self.wish = None
            return
        wish.option = now
        near = now.distance < REACH_UNITS
        if near and is_usable(now.word):
            if not pressed_use and waited < PATIENCE_S:
                return
            if pressed_use:
                self.senses.used(name)
                self.event(f"I pressed use on {name}.")
            self.senses.reached(name)
        elif near:
            self.senses.reached(name)
            self.event(f"I reached {name}.")
        elif waited > PATIENCE_S:
            self.senses.gave_up(name)
            self.event(f"I did not get to {name}.")
            self.counts["gave_up"] += 1
            self.wish = None
            return
        else:
            return
        self.counts["reached"] += 1
        self.wish = None

    def want(self, option_id: str) -> bool:
        """Take a wish from the mind. Returns whether he goes for it. An unknown or empty id changes nothing."""
        option = next((o for o in self.senses.options if o.id == option_id), None)
        if option is None or (self.wish is not None and (self.wish.option.id == option_id or self.clock - self.wish.since < STICK_S)):
            return False
        self.wish = Wish(option, self.clock)
        self.counts["wishes"] += option.word != "way"  # a way is only a direction, nothing to be reached
        return True

    def situation(self, obs: Observation, *, body: str = "") -> tuple[str, set[str]]:
        """What goes into the language model, and the wishes it can choose from."""
        wish = f"Right now I want to go to {self.wish.option.id}." if self.wish else "I do not have a goal right now."
        text = self.senses.words(obs, places=self.places, since_new_s=self.clock - self._last_new, body=body, wish=wish)
        return text, {o.id for o in self.senses.options}


def body_words(chances: list[list[float]], worth: float) -> str:
    """What the moving part of the brain is about to do, so that the thinking part knows it."""
    forward, _, turn, _, _ = chances
    legs = "forward" if forward[1] > 0.5 else "backwards" if forward[2] > 0.4 else "nowhere"
    head = "to the left" if turn[1] + turn[3] > 0.5 else "to the right" if turn[2] + turn[4] > 0.5 else "straight"
    mood = "excited about this place" if worth > 1.2 else "fine here" if worth > 0.4 else "bored here"
    return f"My legs want to go {legs}, my head turns {head}. I feel {mood}."


def screen(obs: Observation) -> tuple[np.ndarray, np.ndarray]:
    """The view as shades of distance and as kinds of things, 18 rows of 32."""
    depth = obs.ray_depth_q16[::2, ::2].astype(np.float32) * (4096.0 / 65535.0)
    shade = np.clip(255.0 * np.log1p(depth / 16.0) / np.log1p(256.0), 0, 255).astype(np.uint8)
    return shade, (obs.ray_mat_entity[::2, ::2] & 0x0F).astype(np.uint8)
