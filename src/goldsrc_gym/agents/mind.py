"""
Rank 6: The language model inside the learning bot. It runs on this computer, in a llama.cpp server.

The bot reads two things from the same model: its words (`think`) and its inner state (`feel`), the numbers in its
last layer that the words come from. The inner state goes straight into the bot's network, see `one_brain.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import json
import os
import pathlib
import secrets
import shutil
import socket
import subprocess
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from goldsrc_gym.envs.live_run import read_json

SELF = """You are Aerzu, a small curious scientist who lives inside the game Half-Life and looks for bugs. \
The text is what you see, feel and remember right now. The body that walks there is your own.
You love places you have not seen, and you try things: doors, buttons, ladders, crates. \
You do not go again and again to what did not work. With little health, you look for a health station. \
If you cannot move, you try another way. If your friend has shown you a way, you love to follow it.
Speak only of things that are in the text.
Think in one short, lively sentence, in the first person. Then say where you want to go. \
Answer only with one line of JSON: {"thought": "...", "want": "<one id from the list>"}"""


# A small model repeats itself. Looking at something else with every thought keeps it awake.
FOCUS = (
    "what you see in front of you", "what just happened", "the thing you want and why", "how your body feels", "a place you have not seen yet",
    "what could be broken here", "a question you ask yourself", "the thing you have not tried yet",
)  # fmt: skip


class MindError(RuntimeError):
    """The language model did not answer."""


@dataclass(slots=True)
class Thought:
    text: str
    want: str  # the id of an option, or empty if the answer named none
    seconds: float


def read_answer(content: str, allowed: set[str]) -> tuple[str, str]:
    """The thought and the wish in an answer. Everything a model writes is only text, so unknown wishes are dropped."""
    start, end = content.find("{"), content.rfind("}")
    try:
        data = json.loads(content[start : end + 1])
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    text = " ".join(str(data.get("thought", "")).split())[:240]
    want = str(data.get("want", ""))
    return text, want if want in allowed else ""


class Mind:
    """Talks to a llama.cpp server on this computer. Other addresses are refused, so nothing leaves the computer."""

    def __init__(self, url: str, *, api_key: str = "", timeout_s: float = 20.0) -> None:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        if parts.scheme != "http" or not (host == "localhost" or _is_loopback(host)):
            raise ValueError("The language model must run on this computer")
        self.url, self.api_key, self.timeout_s = url.rstrip("/"), api_key, timeout_s

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.url + path, json.dumps(body).encode("utf-8"), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as answer:
                return json.loads(answer.read())
        except (OSError, ValueError) as exc:
            raise MindError(f"The language model did not answer: {exc}") from exc

    def write(self, task: str, text: str, *, max_tokens: int = 500, temperature: float = 0.8) -> str:
        answer = self._post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "system", "content": task}, {"role": "user", "content": text}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        try:
            return str(answer["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise MindError("The language model sent an unknown answer") from exc

    def think(self, situation: str, allowed: set[str], focus: str = "", *, temperature: float = 0.8) -> Thought:
        began = time.perf_counter()
        if focus:
            situation += f"\nThis time, think about {focus}."
        text, want = read_answer(self.write(SELF, situation, max_tokens=110, temperature=temperature), allowed)
        return Thought(text, want, time.perf_counter() - began)

    def feel(self, texts: list[str]) -> np.ndarray:
        """The inner state of the model after reading each text, one row of length 1 per text."""
        answer = self._post("/embedding", {"content": texts})
        try:
            rows = sorted(answer, key=lambda r: int(r["index"]))
            state = np.array([np.asarray(r["embedding"], dtype=np.float32).reshape(-1) for r in rows], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise MindError("The language model sent an unknown inner state") from exc
        if state.ndim != 2 or len(state) != len(texts) or not np.all(np.isfinite(state)):
            raise MindError("The language model sent a broken inner state")
        return state


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class MindServer:
    """
    Starts the language model for as long as the bot lives. Only this computer can reach it, and only with a key.

    A model fills gigabytes of memory, so there is one for all programs: if it already runs, it is shared. It answers
    one question after the other, which is faster than several at once with the models that were tried.
    """

    def __init__(
        self, model: pathlib.Path, *, context: int = 4096, device: str = "", program: str = "llama-server",
        folder: pathlib.Path | None = None,
    ) -> None:  # fmt: skip
        folder = folder or pathlib.Path.home() / ".cache" / "goldsrc-gym" / "aerzu"
        self._log, self._note, self._model = folder / "mind.log", folder / "mind.json", str(model.resolve())
        self.process: subprocess.Popen[bytes] | None = None
        shared = self._find_running()
        if shared is not None:
            self.mind = shared
            return
        found = shutil.which(program)
        if found is None:
            raise MindError(f"{program} is missing. Install llama.cpp first, for example with: winget install llama.cpp")
        if not model.is_file():
            raise MindError(f"There is no language model at {model}")
        # Without the last two, the server keeps copies of old conversations in gigabytes of memory
        self._command = [found, "-m", str(model), "-ngl", "99", "-c", str(context), "-np", "1", "--embeddings", "--pooling", "last"]
        self._command += ["--jinja", "--no-webui", "--cache-ram", "0", "--ctx-checkpoints", "0", *(["--device", device] if device else [])]
        self._start()

    def _find_running(self) -> Mind | None:
        note = read_json(self._note) or {}
        if note.get("model") != self._model:
            return None
        try:
            mind = Mind(str(note["url"]), api_key=str(note["key"]))
            mind.feel(["Are you there?"])  # also proves that it is ours, because nobody else takes the key
            return mind
        except (KeyError, ValueError, MindError):
            return None

    def _start(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        key = secrets.token_urlsafe(24)
        self._log.parent.mkdir(parents=True, exist_ok=True)
        with self._log.open("wb") as log:
            # The key goes through the environment, because other programs can read a command line
            self.process = subprocess.Popen(
                [*self._command, "--host", "127.0.0.1", "--port", str(port)],
                env={**os.environ, "LLAMA_API_KEY": key}, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )  # fmt: skip
        self.mind = Mind(f"http://127.0.0.1:{port}", api_key=key)

    def wait(self, seconds: float = 180.0, *, tries: int = 2) -> Mind:
        if self.process is None:
            return self.mind
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.process.poll() is not None:
                tries -= 1
                if tries <= 0:
                    raise MindError(f"The language model stopped while it was loading: {self._last_words()}")
                time.sleep(2.0)  # memory can be short for a moment
                self._start()
            try:
                with urllib.request.urlopen(self.mind.url + "/health", timeout=2.0):
                    note = {"url": self.mind.url, "key": self.mind.api_key, "model": self._model}
                    self._note.write_text(json.dumps(note), encoding="utf-8")
                    return self.mind
            except (OSError, urllib.error.URLError):
                time.sleep(0.5)
        self.close()
        raise MindError("The language model took too long to load")

    def _last_words(self) -> str:
        try:
            lines = [line.strip() for line in self._log.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        except OSError:
            lines = []
        return lines[-1][:200] if lines else "no reason given"

    def close(self) -> None:
        """Stops the model, but only if this program has started it."""
        if self.process is None:
            return
        self._note.unlink(missing_ok=True)
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
