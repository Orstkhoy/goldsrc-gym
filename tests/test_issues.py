"""The "Create issue" button, tested with a stand-in for GitHub. Nothing is ever posted."""

from __future__ import annotations

from collections.abc import Sequence
import http.client
import json
import pathlib
import tempfile
import threading
import unittest

from goldsrc_gym import ActionCmd
from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.bug_store import BugReport, BugStore
from goldsrc_gym.panel import BugInbox, IssueError, IssueTracker, PanelServer, RunWatcher

REPO = "someone/engine"


class FakeGitHub:
    def __init__(self) -> None:
        self.labels = ["bug"]
        self.issues: list[dict[str, str]] = []
        self.broken = False

    def __call__(self, args: Sequence[str], text: str) -> str:
        if self.broken:
            raise IssueError("GitHub refused: no network")
        assert args[args.index("--repo") + 1] == REPO
        match args[0], args[1]:
            case "label", "list":
                return json.dumps([{"name": n} for n in self.labels])
            case "label", "create":
                self.labels.append(args[2])
                return ""
            case "issue", "list":
                return json.dumps(self.issues)
            case "issue", "create":
                assert args[args.index("--label") + 1] in self.labels, "GitHub refuses unknown labels"
                url = f"https://github.com/{REPO}/issues/{len(self.issues) + 1}"
                self.issues.append({"url": url, "body": text, "title": args[args.index("--title") + 1]})
                return f"Creating issue\n{url}"
        raise AssertionError(args)


def bug(map_stem: str = "c1a0c", actions: int = 3) -> BugReport:
    return BugReport(
        rule="L1_HULL_ALL_SOLID", map=map_stem, at=(1257.0, 614.0, -380.0), start_map=map_stem, trace=[ActionCmd(forward_move=1.0)] * actions,
        severity="The player cannot continue", escape="0 of 8 players got free.", replays="3 of 3", needed_actions=3, original_actions=9,
        engine_build="x", summary="s",
    )


class TestCreateIssue(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.store = BugStore(self.dir / "bugs")
        self.github = FakeGitHub()
        self.inbox = BugInbox(self.store, issues=IssueTracker(REPO, self.github))
        self.id = self.store.add(bug()).id

    def test_only_confirmed_bugs_can_be_sent(self) -> None:
        for verdict in (None, "false"):
            self.store.judge(self.id, verdict)
            with self.assertRaisesRegex(IssueError, "marked as real"):
                self.inbox.create_issue(self.id)
        self.assertEqual(self.github.issues, [])

    def test_issue_is_what_the_preview_showed_and_is_linked(self) -> None:
        self.store.judge(self.id, "real")
        preview = self.inbox.preview_issue(self.id)
        assert preview is not None
        url = self.inbox.create_issue(self.id)
        (issue,) = self.github.issues
        self.assertEqual((issue["title"], issue["body"]), (preview["title"], preview["body"]))
        self.assertIn("debug-bot", self.github.labels)
        self.assertEqual(self.inbox.listing()["bugs"][0]["issue_url"], url)
        for text in ("setpos 1257 614 -380", "GSR_QA_REPLAY 1", "started directly"):
            self.assertIn(text, issue["body"])
        self.assertNotIn(str(self.dir), issue["body"])

    def test_a_bug_is_never_posted_twice(self) -> None:
        self.store.judge(self.id, "real")
        urls = {self.inbox.create_issue(self.id)}
        threads = [threading.Thread(target=lambda: urls.add(self.inbox.create_issue(self.id))) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # The link was lost, for example with the local folder, but GitHub still knows the issue
        report = self.store.get(self.id)
        assert report is not None
        report.issue_url = None
        self.store._save(report)
        urls.add(self.inbox.create_issue(self.id))
        self.assertEqual((len(self.github.issues), len(urls)), (1, 1))

    def test_trouble_with_github_is_explained_and_nothing_is_linked(self) -> None:
        self.store.judge(self.id, "real")
        self.github.broken = True
        with self.assertRaisesRegex(IssueError, "no network"):
            self.inbox.create_issue(self.id)
        self.assertIsNone(self.inbox.listing()["bugs"][0]["issue_url"])
        self.assertRaises(ValueError, IssueTracker, "not a repo; rm")

    def test_long_recordings_still_fit_into_an_issue(self) -> None:
        text = IssueTracker(REPO, self.github).preview(bug(actions=6000))["body"]
        self.assertLess(len(text), 65_536)
        self.assertIn("kept by the reporter", text)

    def test_over_http(self) -> None:
        server = PanelServer(RunWatcher(self.dir, Atlas(self.dir / "maps")), port=0, inbox=self.inbox)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def ask(method: str, path: str, **headers: str) -> tuple[int, dict[str, object]]:
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            conn.request(method, path, headers=headers)
            response = conn.getresponse()
            body = json.loads(response.read())
            conn.close()
            return response.status, body

        ours = {"X-GoldSrc-Panel": "1"}
        path = f"/api/bugs/{self.id}/issue"
        self.assertEqual(ask("GET", f"/api/issue-preview/{self.id}")[1]["repo"], REPO)
        self.assertEqual(ask("GET", "/api/issue-preview/..")[0], 404)
        self.assertEqual(ask("POST", path, **ours)[0], 409)
        self.store.judge(self.id, "real")
        self.assertEqual(ask("POST", path)[0], 403)
        self.assertEqual(self.github.issues, [])
        status, answer = ask("POST", path, **ours)
        self.assertEqual((status, answer["url"]), (200, f"https://github.com/{REPO}/issues/1"))


if __name__ == "__main__":
    unittest.main()
