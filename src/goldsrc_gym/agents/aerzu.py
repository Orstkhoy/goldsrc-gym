"""
Rank 6: Ärzu alive: one engine in real time, his body moving about 12 times per second, and his mind thinking all the time.

Everything he sees, thinks and wants goes into one small file, so the control panel can show it. If he may, he also
writes letters about it.
"""

from __future__ import annotations

import base64
from collections import deque
from collections.abc import Callable
import dataclasses
import pathlib
import random
import threading
import time
from typing import Any

import numpy as np
import torch

from goldsrc_gym.agents.inner_life import DECISION_S, InnerLife, body_words, screen
from goldsrc_gym.agents.letters import write_letter
from goldsrc_gym.agents.mind import FOCUS, Mind, MindError, Thought
from goldsrc_gym.agents.talk import answer, asks_for_letter
from goldsrc_gym.agents.one_brain import OneBrain, moved_by_mind, wish_vector
from goldsrc_gym.envs.aerzu_file import Bed, live_file, write_state
from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.campaign_env import BUTTONS, FORWARD, PITCH_DEG, SIDE, YAW_DEG, CampaignEnv
from goldsrc_gym.envs.classroom import Homework
from goldsrc_gym.envs.map_things import Thing
from goldsrc_gym.envs.senses import METER
from goldsrc_gym.envs.ways import WayBook
from goldsrc_gym.envs.worker_pool import EngineWorkerConfig, EngineWorkerPool
from goldsrc_gym.types import ButtonMask, Observation

MAP_S = 240.0
THOUGHTS_KEPT = 40
FIRST_LETTER_S = 90.0
FRIEND_FILE = "friend.txt"


@dataclasses.dataclass(slots=True)
class Letters:
    """How he writes home. `post` sends a subject, a letter and the measured facts, and returns what happened."""

    post: Callable[[str, str, str], str]
    every_s: float = 1200.0
    news: pathlib.Path | None = None  # measured facts about his training, written by whoever trains him

    def training_news(self) -> str:
        try:
            return self.news.read_text(encoding="utf-8")[:3000] if self.news else ""
        except OSError:
            return ""


class Life:
    """Plays until `stop` is set. The mind thinks in its own thread, so a slow thought never freezes the body."""

    def __init__(
        self, brain: OneBrain, mind: Mind | None, config: EngineWorkerConfig, maps: list[str], things: Callable[[str], list[Thing]], *,
        seed: int | None = None, out: pathlib.Path | None = None, atlas: Atlas | None = None,
        letters: Letters | None = None, real_time: bool = True, say: Callable[[str], None] = print,
    ) -> None:  # fmt: skip
        self.brain, self.mind, self.config, self.maps = brain, mind, config, maps
        self.real_time, self.say = real_time, say
        self.letters = letters
        self.rng = random.Random(seed)
        self.dice = torch.Generator().manual_seed(self.rng.randrange(2**31))
        self.out = out or live_file()
        self.atlas = atlas
        self.stop = threading.Event()
        self.bed = Bed(self.out)
        self._next_look = 0.0
        self.homework = Homework(self.out.parent)
        self._try: list[str] = []  # maps that his friend has just shown him
        self.thoughts: deque[dict[str, Any]] = deque(maxlen=THOUGHTS_KEPT)
        self.diary: deque[dict[str, Any]] = deque(maxlen=THOUGHTS_KEPT)
        self.inner = InnerLife(things, book=WayBook(self.out.parent / "ways"), tell=lambda text: self.diary.append({"at": time.time(), "text": text}))
        self.counts = {"thoughts": 0, "maps": 0, "letters": 0}
        self.talk: deque[dict[str, Any]] = deque(maxlen=20)
        self.last_letter: dict[str, Any] | None = None
        self.trail: deque[tuple[int, int]] = deque(maxlen=1500)
        self._lock = threading.Lock()
        self._situation: tuple[str, set[str]] | None = None
        self._state = torch.zeros(1, len(brain.usual_state))
        self._mind_note = "" if mind is not None else "He plays without a language model"
        self._thinking = 0.0
        self._feeling = ""
        self._write_now = threading.Event()
        self._asked = ""  # the words with which his friend asked for a letter

    # -- the mind ------------------------------------------------------------------------------------------------------

    def _think_all_the_time(self, mind: Mind) -> None:
        while not self.stop.is_set():
            with self._lock:
                now = self._situation
                focus = FOCUS[self.counts["thoughts"] % len(FOCUS)]
            if now is None:
                time.sleep(0.05)
                continue
            text, allowed = now
            try:
                thought = mind.think(text, allowed, focus)
                state = mind.feel([f"{text}\n{thought.text}"])
            except MindError as exc:
                self._mind_note = str(exc)[:200]
                self.stop.wait(2.0)
                continue
            if state.shape[1] != self._state.shape[1]:
                self._mind_note = f"His network knows a language model with {self._state.shape[1]} numbers, this one has {state.shape[1]}"
                return
            self._take_in(thought, torch.from_numpy(state))

    def _take_in(self, thought: Thought, state: torch.Tensor) -> None:
        with self._lock:
            self._mind_note = ""
            self._state = state
            self._thinking = thought.seconds
            self.counts["thoughts"] += 1
            new = self.inner.want(thought.want)
            self.thoughts.append({"at": time.time(), "text": thought.text, "want": thought.want, "new": new})

    # -- his owner -----------------------------------------------------------------------------------------------------

    def _listen_and_answer(self, mind: Mind) -> None:
        while not self.stop.wait(0.2):
            for question in self.bed.listen():
                entry = {"at": time.time(), "you": question, "he": ""}
                with self._lock:
                    before = [(t["you"], t["he"]) for t in self.talk if t["he"]]
                    self.talk.append(entry)
                    # He also hears it while he plays, so it can change what he thinks and wants
                    self.inner.event(f"My friend said to me: {question}")
                facts = self.facts()
                if self.letters is not None and asks_for_letter(question):
                    self._asked = question
                    self._write_now.set()
                    facts += "\nMy friend has just asked me for an email. I am writing it now, and it will arrive in a moment."
                try:
                    said = answer(mind, question, facts, before)
                except MindError as exc:
                    said = f"({exc})"
                with self._lock:
                    entry["he"] = said

    # -- letters -------------------------------------------------------------------------------------------------------

    def facts(self) -> str:
        """What he may write about. Nothing else is true."""
        with self._lock:
            c, lines = {**self.counts, **self.inner.counts}, [d["text"] for d in self.diary]
            thoughts = [t["text"] for t in list(self.thoughts)[-6:] if t["text"]]
            goal = f"I am going to {self.inner.wish.option.id}." if self.inner.wish else "I have no goal at the moment."
            now = f"Right now I am on the map {self.inner.senses.stem} and know {self.inner.places} places here. {goal}"
            seen = ", ".join(o.id for o in self.inner.senses.options if o.box is not None) or "nothing with a name"
        out = [
            f"{now} In front of me I see: {seen}. {self._feeling}",
            f"Since I woke up I thought {c['thoughts']} times, played {c['maps']} maps and died {c['deaths']} times.",
            f"I set myself {c['wishes']} goals, like doors or buttons, and reached {c['reached']} of them.",
            "My diary, oldest first: " + " ".join(lines[-25:]),
            "My last thoughts: " + " / ".join(thoughts),
        ]
        if about := self._about_friend():
            out.append(f"Who my friend is, the one I talk with and write to: {about}")
        if self.letters is not None:
            last = f" The last one was called: {self.last_letter['subject']}." if self.last_letter else ""
            out.append(f"I can send emails, but only to my friend. I write one every {self.letters.every_s / 60:.0f} minutes, or when my friend asks.{last}")
        else:
            out.append("I cannot send emails at the moment, because my letters are switched off.")
        if self.letters is not None and (news := self.letters.training_news()):
            out.append("From my training: " + news)
        return "\n".join(out)

    def _about_friend(self) -> str:
        """What his friend wrote about themselves, in a file on this computer."""
        try:
            return " ".join((self.out.parent / FRIEND_FILE).read_text(encoding="utf-8").split())[:1000]
        except OSError:
            return ""

    def _write_home(self, mind: Mind, letters: Letters) -> None:
        wait, used = min(FIRST_LETTER_S, letters.every_s), []
        while not self.stop.is_set():
            asked = ""
            if self._write_now.wait(min(wait, 0.5)):
                self._write_now.clear()
                asked = f"\nMy friend asked me for this letter with these words, so I answer them: {self._asked}"
            elif (wait := wait - 0.5) > 0.0:
                continue
            wait = letters.every_s
            try:
                subject, body = write_letter(mind, self.facts() + asked, used=used[-5:])
            except MindError as exc:
                self.say(f"[AERZU] No letter this time: {exc}")
                continue
            used.append(subject)
            self.say(f"[AERZU] {letters.post(subject, body, self._measured(letters))}")
            with self._lock:
                self.counts["letters"] += 1
                self.last_letter = {"at": time.time(), "subject": subject, "text": body}
                self.diary.append({"at": time.time(), "text": f"I wrote a letter: {subject}"})

    def _measured(self, letters: Letters) -> str:
        c = {**self.counts, **self.inner.counts}
        own = f"{c['maps']} maps since I woke up, {c['reached']} of {c['wishes']} goals reached, {c['deaths']} deaths."
        return "\n".join(x for x in (own, letters.training_news()) if x)

    # -- the body ------------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def _decide(self, seen: tuple[torch.Tensor, ...]) -> tuple[np.ndarray, float, float, list[list[float]]]:
        option = self.inner.wish.option if self.inner.wish else None
        alone, _ = self.brain(*seen)
        together, worth = self.brain(*seen, self._state, torch.from_numpy(wish_vector(option))[None])
        choice = torch.cat([torch.multinomial(p.exp(), 1, generator=self.dice) for p in together], dim=-1)
        return choice.numpy(), float(worth[0]), moved_by_mind(alone, together), [p.exp()[0].tolist() for p in together]

    def run(self, seconds: float | None = None) -> None:
        end = time.monotonic() + seconds if seconds is not None else float("inf")
        threads = []
        if self.mind is not None:
            threads.append(threading.Thread(target=self._think_all_the_time, args=(self.mind,), name="aerzu-mind", daemon=True))
            threads.append(threading.Thread(target=self._listen_and_answer, args=(self.mind,), name="aerzu-ears", daemon=True))
            if self.letters is not None:
                threads.append(threading.Thread(target=self._write_home, args=(self.mind, self.letters), name="aerzu-letters", daemon=True))
        self.bed.bell_rings()  # an old one does not count
        self.bed.listen()
        for thread in threads:
            thread.start()
        try:
            while not self.stop.is_set() and time.monotonic() < end:
                shown = bool(self._try)
                stem = self._try.pop(0) if shown else self.rng.choice(self.maps)
                try:
                    self._play_map(stem, min(end, time.monotonic() + MAP_S), eager=shown)
                except (OSError, RuntimeError, TimeoutError) as exc:
                    self.say(f"[AERZU] {stem} does not work: {str(exc)[:150]}")
                    self.stop.wait(1.0)
        finally:
            self.stop.set()
            for thread in threads:
                thread.join(self.mind.timeout_s if self.mind else 0.0)
            self._publish({"status": "asleep"})

    def _play_map(self, stem: str, end: float, *, eager: bool = False) -> None:
        pool = EngineWorkerPool(1, dataclasses.replace(self.config, initial_map=stem), seed=self.rng.randrange(2**31))
        try:
            env = CampaignEnv(pool, episode_steps=10**9, atlas=self.atlas)
            obs = env.reset()
            with self._lock:
                self.inner.wake_up(stem)
                self.counts["maps"] += 1
            self.trail.clear()
            here, choice = stem, np.zeros((1, 5), dtype=int)
            while not self.stop.is_set() and time.monotonic() < end:
                began = time.monotonic()
                if began >= self._next_look:
                    self._next_look = began + 0.5
                    if self.bed.bell_rings():
                        self.stop.set()
                    if lesson := self.homework.new():
                        # He starts where his friend started, and walks on into the next maps from there
                        self._try = lesson[:1]
                        with self._lock:
                            self.inner.event(f"My friend showed me the way on {', '.join(lesson)}. I want to try it at once!")
                        break
                shm = pool.workers[0].shm.buffer
                raw, now_on = shm.read_observation(), shm.read_oracle_telemetry().map_stem
                if now_on != here:
                    here = now_on
                    self.trail.clear()
                point = (round(float(raw.origin_g[0])), round(float(raw.origin_g[1])))
                if not self.trail or self.trail[-1] != point:
                    self.trail.append(point)
                with self._lock:
                    self.inner.notice(raw, here, env.visited(0), pressed_use=bool(BUTTONS[int(choice[0, 4])] & int(ButtonMask.USE)))
                    if eager:
                        eager = not self.inner.want("friends_way")
                    seen = tuple(torch.from_numpy(a) for a in (obs.view, obs.memory, obs.body))
                    choice, worth, moved, chances = self._decide(seen)
                    feeling = body_words(chances, worth)
                    self._feeling = f"My health is {raw.health} of 100. {feeling}"
                    self._situation = self.inner.situation(raw, body=feeling)
                self._show(raw, here, choice[0], worth, moved)
                obs, _, died, _ = env.step(choice)
                if died[0]:
                    with self._lock:
                        self.inner.died()
                    self.trail.clear()
                if self.real_time:
                    self.stop.wait(max(0.0, DECISION_S - (time.monotonic() - began)))
        finally:
            pool.close()

    # -- what others see of him ----------------------------------------------------------------------------------------

    def _show(self, raw: Observation, stem: str, choice: np.ndarray, worth: float, moved: float) -> None:
        shade, kind = screen(raw)
        wish = self.inner.wish
        forward, side, turn, look, button = (int(c) for c in choice)
        self._publish(
            {
                "status": "awake",
                "map": stem,
                "health": int(raw.health),
                "at": [round(float(v)) for v in raw.origin_g],
                "yaw": round(float(raw.view_angles_deg[0]), 1),
                "pitch": round(float(raw.view_angles_deg[1]), 1),
                "places": self.inner.places,
                "depth": base64.b64encode(shade.tobytes()).decode("ascii"),
                "kind": base64.b64encode(kind.tobytes()).decode("ascii"),
                "sees": [
                    {"id": o.id, "word": o.word, "m": round(o.distance / METER, 1), "box": [round(v, 3) for v in o.box]}
                    for o in self.inner.senses.options
                    if o.box is not None
                ],
                "wish": None if wish is None else {
                    "id": wish.option.id, "word": wish.option.word, "angle": round(wish.option.angle, 1), "up": round(wish.option.up, 1),
                    "m": round(wish.option.distance / METER, 1), "at": [round(v) for v in wish.option.at],
                    "since": round(self.inner.clock - wish.since, 1),
                },
                "does": {
                    "forward": FORWARD[forward], "side": SIDE[side], "turn": YAW_DEG[turn], "look": PITCH_DEG[look], "buttons": BUTTONS[button],
                },
                "moved_by_mind": round(moved, 3),
                "nerve": round(float(self.brain.nerve.weight.detach().norm()), 3),
                "worth": round(worth, 2),
                "thinking_s": round(self._thinking, 2),
                "situation": self._situation[0] if self._situation else "",
                "trail": [c for p in list(self.trail)[::2] for c in p],
            }
        )  # fmt: skip

    def _publish(self, changes: dict[str, Any]) -> None:
        with self._lock:
            state = {
                "thoughts": list(self.thoughts)[::-1], "diary": list(self.diary)[::-1], "letter": self.last_letter,
                "talk": [dict(t) for t in self.talk],
                "counts": {**self.counts, **self.inner.counts}, "mind_note": self._mind_note, "has_mind": self.mind is not None, **changes,
            }  # fmt: skip
        write_state(self.out, state)
