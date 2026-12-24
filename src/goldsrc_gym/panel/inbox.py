"""
Rank 7: The bug inbox of the control panel. Lists proven bugs, takes verdicts, and starts the game to watch one.
"""

from __future__ import annotations

import pathlib
import subprocess
from typing import Any

from goldsrc_gym.envs.bug_store import BugStore
from goldsrc_gym.envs.worker_pool import split_game_dir


class BugInbox:
    def __init__(
        self, store: BugStore, *, game_bin: pathlib.Path | None = None, game_dir: pathlib.Path | None = None
    ) -> None:
        self.store = store
        self.game_bin = game_bin
        self.game_dir = game_dir
        self._game: subprocess.Popen[bytes] | None = None

    @property
    def can_watch(self) -> bool:
        return self.game_bin is not None and self.game_dir is not None

    def listing(self) -> dict[str, Any]:
        reports = sorted(self.store.all(), key=lambda r: (r.verdict is not None, -r.found))
        real, judged = self.store.trust()
        return {
            "bugs": [
                {
                    "id": r.id,
                    "title": r.title,
                    "map": r.map,
                    "at": [round(v) for v in r.at],
                    "level": r.level,
                    "severity": r.severity,
                    "escape": r.escape,
                    "how": r.how.replace("`", ""),
                    "replays": r.replays,
                    "seen": r.seen,
                    "found": r.found,
                    "verdict": r.verdict,
                    "draft": r.markdown(),
                }
                for r in reports
            ],
            "real": real,
            "judged": judged,
            "can_watch": self.can_watch,
        }

    def judge(self, bug_id: str, verdict: str) -> bool:
        try:
            return self.store.judge(bug_id, None if verdict == "open" else verdict)
        except ValueError:
            return False

    def watch(self, bug_id: str) -> bool:
        """Play the recording in the normal game window. One window at a time."""
        try:
            report = self.store.get(bug_id)
        except ValueError:
            return False
        if report is None or self.game_bin is None or self.game_dir is None:
            return False
        if self._game is not None and self._game.poll() is None:
            self._game.terminate()
            self._game.wait(5.0)
        base, mod = split_game_dir(self.game_dir)
        recording = self.store.folder / f"{report.id}.replay"
        self._game = subprocess.Popen(
            [str(self.game_bin), f"--base={base}", f"--game={mod}", f"--replay={recording}"],
            shell=False,
            cwd=str(self.game_bin.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
