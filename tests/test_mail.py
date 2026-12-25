"""Mail reports, tested with a stand-in mail server. Nothing is ever sent."""

from __future__ import annotations

import contextlib
import io
import os
import pathlib
import smtplib
import sys
import tempfile
import unittest
from unittest import mock
import uuid

from goldsrc_gym import ActionCmd, cli
from goldsrc_gym.agents import mail
from goldsrc_gym.agents.bug_hunt import HuntResult
from goldsrc_gym.envs.bug_store import BugReport, BugStore

ME = "someone@example.com"


def bug(map_stem: str, severity: str = "The player cannot continue") -> BugReport:
    return BugReport(
        rule="L1_HULL_ALL_SOLID", map=map_stem, at=(1.0, 2.0, 3.0), start_map=map_stem, trace=[ActionCmd()], severity=severity,
        escape="0 of 8 players got free.", replays="3 of 3", needed_actions=0, original_actions=9, engine_build="x", summary="s",
    )


class FakeServer:
    sent: list = []
    password = "abcdefghijklmnop"

    def __init__(self, host: str, port: int, **_: object) -> None:
        assert (host, port) == ("smtp.gmail.com", 465)

    def __enter__(self) -> FakeServer:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def login(self, user: str, password: str) -> None:
        if password != self.password:
            raise smtplib.SMTPAuthenticationError(535, b"no")

    def send_message(self, message: object) -> None:
        self.sent.append(message)


class TestMail(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.secret = f"goldsrc-gym-test-{uuid.uuid4().hex[:8]}"
        self.addCleanup(mail.forget_password, self.secret)
        FakeServer.sent = []
        self.learner = mock.Mock()  # the real one would write into the user's own folder
        self.learner.end_of_hunt.return_value = "The learning bot found 90 places per round"
        env = {k: v for k, v in os.environ.items() if k != mail.PASSWORD_VARIABLE}
        for patch in (
            mock.patch.object(smtplib, "SMTP_SSL", FakeServer),
            mock.patch.object(mail, "settings_path", lambda: self.dir / "mail.json"),
            mock.patch.object(mail.load_password, "__defaults__", (self.secret,)),
            mock.patch.object(mail.store_password, "__defaults__", (self.secret,)),
            mock.patch.object(mail.forget_password, "__defaults__", (self.secret,)),
            mock.patch.dict(os.environ, env, clear=True),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _cli(self, *argv: str, password: str = "") -> tuple[int, str]:
        out = io.StringIO()
        with mock.patch("getpass.getpass", return_value=password), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            return cli.main(["mail", *argv]), out.getvalue()

    def test_mail_about_one_bug_only_goes_to_the_owner(self) -> None:
        message = mail.bug_mail(mail.MailSettings(ME), bug("c1a0c"))
        self.assertEqual((message["From"], message["To"], message["Cc"]), (ME, ME, None))
        self.assertEqual(message["Subject"], "Debug bots: new bug on c1a0c, blocks the game")
        self.assertIn("Position: 1 2 3", message.get_content())
        self.assertNotIn(str(pathlib.Path.home()), message.get_content())
        harmless = mail.bug_mail(mail.MailSettings(ME), bug("c1a1", "Some players cannot get free"))
        self.assertEqual(harmless["Subject"], "Debug bots: new bug on c1a1")

    def test_summary_lists_blocking_bugs_first(self) -> None:
        bugs = [bug("c1a1", "Some players cannot get free"), bug("c1a0c")]
        message = mail.summary_mail(mail.MailSettings(ME), bugs, maps_played=5, hours=2, known_again=1, thrown_away=7)
        self.assertEqual((message["To"], message["Subject"]), (ME, "Debug bots: hunt over, 2 new bugs"))
        text = message.get_content()
        self.assertLess(text.index("c1a0c"), text.index("c1a1"))
        self.assertIn("harmless: 7", text)

    def test_bad_addresses_are_refused(self) -> None:
        for address in ("nobody", "a@b", "a@example.com, b@example.com", "a@example.com\nBcc: b@example.com"):
            with self.assertRaises(ValueError):
                mail.MailSettings(address)

    @unittest.skipUnless(sys.platform == "win32", "uses the Windows Credential Manager")
    def test_setup_stores_the_password_safely_and_off_deletes_it(self) -> None:
        code, text = self._cli("setup", ME, password="abcd efgh ijkl mnop")
        self.assertEqual(code, 0, text)
        self.assertEqual(len(FakeServer.sent), 1)
        self.assertEqual(mail.load_password(), "abcd efgh ijkl mnop")
        for path in self.dir.rglob("*"):
            self.assertNotIn("abcd", path.read_text(encoding="utf-8"))
        self.assertNotIn("abcd", text)
        self.assertIn(ME, self._cli("status")[1])
        self._cli("off")
        self.assertIsNone(mail.load_password())
        self.assertIn("Off", self._cli("status")[1])

    def test_wrong_password_saves_nothing(self) -> None:
        code, text = self._cli("setup", ME, password="wrong")
        self.assertEqual(code, 1)
        self.assertIn("app password", text)
        self.assertIsNone(mail.load_settings())
        self.assertIsNone(mail.load_password())

    def _hunt(self, *new_bugs: BugReport, options: tuple[str, ...] = ()) -> str:
        """Run the hunt command with a stand-in for the bots, which find `new_bugs`."""

        def fake_hunt(_config: object, _maps: object, store: BugStore, **options: object) -> HuntResult:
            for found in new_bugs:
                sent = len(FakeServer.sent)
                options["on_new_bug"](store.add(found))  # type: ignore[operator]
                self.sent_at_once.append(len(FakeServer.sent) - sent)
            return HuntResult(maps_played=3, game_seconds=3600.0, new_bugs=[b.id for b in new_bugs])

        self.sent_at_once: list[int] = []
        out = io.StringIO()
        with (
            mock.patch.object(cli, "hunt", fake_hunt),
            mock.patch.object(cli, "LiveRun"),  # would write into the user's own folder
            mock.patch.object(cli, "Atlas"),
            mock.patch.object(cli, "_learner", return_value=self.learner) as self.asked_for_learner,
            contextlib.redirect_stdout(out),
        ):
            code = cli.main(
                ["hunt", "--engine-bin", "x", "--game-dir", "x", "--maps", "c1a0", "--bugs-dir", str(self.dir / "bugs"), *options]
            )
        self.assertEqual(code, 0)
        return out.getvalue()

    def test_every_new_bug_is_mailed_at_once_and_a_summary_at_the_end(self) -> None:
        self._hunt(bug("c1a0c"))
        self.assertEqual(FakeServer.sent, [], "nothing is sent before the user has set it up")
        mail.save_settings(mail.MailSettings(ME))
        os.environ[mail.PASSWORD_VARIABLE] = FakeServer.password
        self._hunt(bug("c1a0c"), bug("c2a1"))
        self.assertEqual(self.sent_at_once, [1, 1])
        self.assertEqual(
            [m["Subject"] for m in FakeServer.sent],
            ["Debug bots: new bug on c1a0c, blocks the game", "Debug bots: new bug on c2a1, blocks the game",
             "Debug bots: hunt over, 2 new bugs"],
        )

    def test_summary_also_comes_when_nothing_was_found(self) -> None:
        mail.save_settings(mail.MailSettings(ME))
        os.environ[mail.PASSWORD_VARIABLE] = FakeServer.password
        self._hunt()
        self.assertEqual([m["Subject"] for m in FakeServer.sent], ["Debug bots: hunt over, no new bugs"])

    def test_summary_says_whether_learning_helps(self) -> None:
        mail.save_settings(mail.MailSettings(ME))
        os.environ[mail.PASSWORD_VARIABLE] = FakeServer.password
        self.assertIn("[LEARN] The learning bot found 90 places per round\n", self._hunt())
        self.assertIn("The learning bot found 90 places per round.\n", FakeServer.sent[-1].get_content())
        self.assertNotIn("[LEARN]", self._hunt(options=("--no-learn",)))
        self.asked_for_learner.assert_not_called()
        self.assertNotIn("learning", FakeServer.sent[-1].get_content())

    def test_hunt_goes_on_without_pytorch(self) -> None:
        out = io.StringIO()
        with mock.patch.object(cli, "is_torch_available", return_value=False), contextlib.redirect_stdout(out):
            self.assertIsNone(cli._learner(mock.Mock(seed=0, policy=None)))
        self.assertIn("Nobody learns from this hunt", out.getvalue())

    def test_mail_trouble_never_stops_a_hunt(self) -> None:
        mail.save_settings(mail.MailSettings(ME))
        os.environ[mail.PASSWORD_VARIABLE] = "revoked"
        self.assertEqual(self._hunt(bug("c1a0c")).count("Not sent"), 2)
        self.assertEqual(FakeServer.sent, [])


if __name__ == "__main__":
    unittest.main()
