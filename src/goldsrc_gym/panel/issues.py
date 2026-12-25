"""
Rank 7: Turns a bug that a person confirmed into a GitHub issue, using the `gh` program and its sign-in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import re
import subprocess

from goldsrc_gym.envs.bug_store import BugReport

LABEL = "debug-bot"
MAX_BODY = 60_000  # GitHub accepts 65,536 characters
_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_ISSUE_URL = re.compile(r"^https://github\.com/[^/\s]+/[^/\s]+/issues/\d+$")

Run = Callable[[Sequence[str], str], str]


class IssueError(Exception):
    """The issue was not created. The message is meant for the user."""


def run_gh(args: Sequence[str], text: str = "") -> str:
    try:
        done = subprocess.run(
            ["gh", *args], input=text, capture_output=True, text=True, encoding="utf-8", timeout=60, shell=False
        )
    except FileNotFoundError:
        raise IssueError("The GitHub program `gh` is not installed. Get it at https://cli.github.com") from None
    except subprocess.TimeoutExpired:
        raise IssueError("GitHub did not answer in time. Check the issue list before you try again.") from None
    if done.returncode != 0:
        reason = (done.stderr.strip().splitlines() or ["no reason given"])[-1][:300]
        raise IssueError(f"GitHub refused: {reason}")
    return done.stdout.strip()


class IssueTracker:
    def __init__(self, repo: str, run: Run = run_gh) -> None:
        if not _REPO.match(repo):
            raise ValueError(f"Not a repository name: {repo!r}")
        self.repo = repo
        self._run = run

    @staticmethod
    def _marker(report: BugReport) -> str:
        return f"<!-- {LABEL}:{report.id} -->"

    def preview(self, report: BugReport) -> dict[str, str]:
        """Exactly what `create` would post."""
        recording = f"\n<details><summary>Recording ({report.id}.replay)</summary>\n\n```\n{report.replay_file()}```\n\n</details>\n"
        body = report.markdown()
        if len(body) + len(recording) < MAX_BODY:
            body += recording
        else:
            body += "\nThe recording is too long for an issue and is kept by the reporter.\n"
        return {"repo": self.repo, "title": f"[Debug bot] {report.title} on {report.map}", "body": f"{body}\n{self._marker(report)}\n"}

    def find(self, report: BugReport) -> str | None:
        """The issue that already exists for this bug, open or closed."""
        args = ["issue", "list", "--repo", self.repo, "--state", "all", "--label", LABEL, "--limit", "1000", "--json", "url,body"]
        marker = self._marker(report)
        return next((i["url"] for i in json.loads(self._run(args, "") or "[]") if marker in i["body"]), None)

    def create(self, report: BugReport) -> str:
        """Post the issue and return its address. Returns the existing one instead of posting twice."""
        if report.verdict != "real":
            raise IssueError("Only bugs that you marked as real can be sent.")
        labels = json.loads(self._run(["label", "list", "--repo", self.repo, "--limit", "500", "--json", "name"], "") or "[]")
        if LABEL not in {x["name"] for x in labels}:
            self._run(
                ["label", "create", LABEL, "--repo", self.repo, "--color", "5319E7", "--description", "Found and proven by a debug bot"], ""
            )
        elif (known := self.find(report)) is not None:
            return known
        issue = self.preview(report)
        url = self._run(
            ["issue", "create", "--repo", self.repo, "--title", issue["title"], "--label", LABEL, "--body-file", "-"], issue["body"]
        ).splitlines()
        if not url or not _ISSUE_URL.match(url[-1]):
            raise IssueError("GitHub gave an unexpected answer. Check the issue list before you try again.")
        return url[-1]
