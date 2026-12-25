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

    def test_mail_lists_blocking_bugs_first_and_only_goes_to_the_owner(self) -> None:
        message = mail.bug_mail(mail.MailSettings(ME), [bug("c1a1", "Some players cannot get free"), bug("c1a0c")], maps_played=5, hours=2)
        self.assertEqual((message["From"], message["To"], message["Cc"]), (ME, ME, None))
        self.assertEqual(message["Subject"], "Debug bots: 2 new bugs, 1 blocking the game")
        text = message.get_content()
        self.assertLess(text.index("c1a0c"), text.index("c1a1"))
        self.assertNotIn(str(pathlib.Path.home()), text)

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

    def test_hunt_mails_only_new_bugs_and_survives_mail_trouble(self) -> None:
        store = BugStore(self.dir / "bugs")
        new = store.add(bug("c1a0c"))
        result = HuntResult(maps_played=3, game_seconds=3600.0, new_bugs=[new.id, new.id])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli._mail_new_bugs(store, result)  # not set up
            mail.save_settings(mail.MailSettings(ME))
            os.environ[mail.PASSWORD_VARIABLE] = FakeServer.password
            cli._mail_new_bugs(store, HuntResult())  # nothing new
            self.assertEqual(FakeServer.sent, [])
            cli._mail_new_bugs(store, result)
            self.assertEqual([m["Subject"] for m in FakeServer.sent], ["Debug bots: 1 new bug, 1 blocking the game"])
            os.environ[mail.PASSWORD_VARIABLE] = "revoked"
            cli._mail_new_bugs(store, result)
        self.assertIn("Not sent", out.getvalue())


if __name__ == "__main__":
    unittest.main()
