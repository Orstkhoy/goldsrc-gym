"""
Rank 7: The bug inbox of the control panel. Lists proven bugs, takes verdicts, and starts the game to watch one.
"""

from __future__ import annotations

import pathlib
import subprocess
import threading
from typing import Any

from goldsrc_gym.envs.bug_store import BugStore
from goldsrc_gym.envs.worker_pool import split_game_dir
from goldsrc_gym.panel.issues import IssueError, IssueTracker


class BugInbox:
    def __init__(
        self,
        store: BugStore,
        *,
        game_bin: pathlib.Path | None = None,
        game_dir: pathlib.Path | None = None,
        issues: IssueTracker | None = None,
    ) -> None:
        self.store = store
        self.issues = issues
        self._posting = threading.Lock()  # a double click must not create two issues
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
                    "issue_url": r.issue_url,
                }
                for r in reports
            ],
            "real": real,
            "judged": judged,
            "can_watch": self.can_watch,
            "issue_repo": self.issues.repo if self.issues is not None else None,
        }

    def preview_issue(self, bug_id: str) -> dict[str, str] | None:
        try:
            report = self.store.get(bug_id)
        except ValueError:
            return None
        return self.issues.preview(report) if report is not None and self.issues is not None else None

    def create_issue(self, bug_id: str) -> str:
        """Post a confirmed bug and return the address of its issue."""
        if self.issues is None:
            raise IssueError("No repository is set up for issues.")
        with self._posting:
            try:
                report = self.store.get(bug_id)
            except ValueError:
                report = None
            if report is None:
                raise IssueError("This bug is not in the inbox.")
            if report.issue_url:
                return report.issue_url
            url = self.issues.create(report)
            self.store.link_issue(bug_id, url)
            return url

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
