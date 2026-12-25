"""Replies to bug mails, tested with a stand-in mailbox: a few words from the user work, and nothing else does."""

from __future__ import annotations

from email.message import EmailMessage
import imaplib
import json
import pathlib
import smtplib
import tempfile
import threading
import unittest
from unittest import mock

from goldsrc_gym.agents import mail, replies
from goldsrc_gym.envs.bug_store import BugReport, BugStore
from goldsrc_gym.types import ActionCmd

ME = "someone@example.com"


def bug(map_stem: str, **changes: object) -> BugReport:
    facts: dict[str, object] = dict(
        rule="L1_HULL_ALL_SOLID", map=map_stem, at=(1.0, 2.0, 3.0), start_map=map_stem, trace=[ActionCmd()],
        severity="The player cannot continue", escape="0 of 8 players got free.", replays="3 of 3", needed_actions=0,
        original_actions=9, engine_build="x", summary="s",
    )
    return BugReport(**{**facts, **changes})  # type: ignore[arg-type]


class FakeBox:
    """Stands in for `imaplib.IMAP4_SSL`."""

    mails: list[bytes] = []
    opened: list[tuple[str, bool]] = []
    logins = 0
    broken = False

    def __init__(self, host: str, port: int, **_: object) -> None:
        assert (host, port) == ("imap.gmail.com", 993)
        if FakeBox.broken:
            raise OSError("no network")

    def login(self, user: str, password: str) -> None:
        assert (user, password) == (ME, "secretpassword")
        FakeBox.logins += 1

    def logout(self) -> None:
        return None

    def list(self) -> tuple[str, list[bytes]]:
        return "OK", [b'(\\HasNoChildren) "/" "INBOX"', b'(\\All \\HasNoChildren) "/" "[Gmail]/Alle Nachrichten"']

    def select(self, folder: str, readonly: bool = False) -> tuple[str, list[bytes]]:
        FakeBox.opened.append((folder, readonly))
        return "OK", [b"1"]

    def uid(self, command: str, *args: object) -> tuple[str, list[object]]:
        if command == "SEARCH":
            assert args[0] == "SINCE" and args[2:] == ("FROM", f'"{ME}"', "SUBJECT", '"gsr"'), args
            return "OK", [b" ".join(str(i).encode() for i in range(len(FakeBox.mails)))]
        assert command == "FETCH" and "BODY.PEEK" in str(args[1]), "nothing may be marked as read"
        return "OK", [(b"header", FakeBox.mails[int(args[0])]), b")"]  # type: ignore[call-overload]


class FakeServer:
    sent: list[EmailMessage] = []

    def __init__(self, *_: object, **__: object) -> None:
        return None

    def __enter__(self) -> FakeServer:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def login(self, *_: object) -> None:
        return None

    def send_message(self, message: EmailMessage) -> None:
        self.sent.append(message)


class TestReplies(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        FakeBox.mails, FakeBox.opened, FakeBox.logins, FakeBox.broken = [], [], 0, False
        FakeServer.sent = []
        for patch in (
            mock.patch.object(imaplib, "IMAP4_SSL", FakeBox),
            mock.patch.object(smtplib, "SMTP_SSL", FakeServer),
            mock.patch.object(mail, "settings_path", lambda: self.dir / "mail.json"),
            mock.patch.object(replies, "default_runs_dir", lambda: self.dir / "runs"),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.settings = mail.MailSettings(ME)
        self.key = mail.load_reply_key(create=True) or ""
        self.store = BugStore(self.dir / "bugs")
        self.bug, self.other = self.store.add(bug("c2a1")), self.store.add(bug("c2a5"))
        self.reader = self._reader()

    def _reader(self) -> replies.ReplyReader:
        return replies.ReplyReader(self.settings, "secret password", self.key, self.store, self.dir / "seen.json")

    def _reply(self, text: str, *, about: str | None = None, sender: str = ME, subject: str | None = None, html: bool = False) -> None:
        message = EmailMessage()
        message["From"] = sender
        message["To"] = ME
        message["Message-ID"] = f"<{len(FakeBox.mails)}@example.com>"
        message["Subject"] = subject or f"Re: Debug bots: new bug [gsr-{mail.reply_code(self.key, about or self.bug.id)}]"
        message.set_content(text, subtype="html" if html else "plain")
        FakeBox.mails.append(message.as_bytes())

    def _verdicts(self) -> dict[str, str | None]:
        return {b.map: b.verdict for b in self.store.all()}

    def test_one_word_judges_exactly_this_bug_and_is_confirmed(self) -> None:
        self._reply("Real!\n\nAm 25.12. schrieb someone:\n> false")
        self.assertEqual([r.word for r in self.reader.poll()], ["real"])
        self.assertEqual(self._verdicts(), {"c2a1": "real", "c2a5": None})
        self.assertEqual(FakeServer.sent[0]["To"], ME)
        self.assertIn("c2a1 is marked as real", FakeServer.sent[0]["Subject"])
        self.assertIn("Still to judge: 1", FakeServer.sent[0].get_content())
        self._reply("<div>false alarm</div><br><blockquote>real</blockquote>", about=self.other.id, html=True)
        self._reply("undo")
        self.reader.poll()
        self.assertEqual(self._verdicts(), {"c2a1": None, "c2a5": "false"})

    def test_our_own_mails_carry_the_code_and_are_not_mistaken_for_replies(self) -> None:
        for sent in (
            mail.bug_mail(self.settings, self.bug),
            mail.summary_mail(self.settings, [self.bug], maps_played=1, hours=1, known_again=0, thrown_away=0),
        ):
            self.assertRegex(sent["Subject"], r"\[gsr-[0-9a-f]{16}\]$")
            self.assertIn("answer this mail with one word", sent.get_content())
            sent["Message-ID"] = "<own@example.com>"
            FakeBox.mails.append(sent.as_bytes())
        self.assertEqual(self.reader.poll(), [])
        mail.reply_key_path().unlink()
        self.assertNotIn("gsr-", mail.bug_mail(self.settings, self.bug)["Subject"], "no code while replies are off")

    def test_forged_mails_do_nothing(self) -> None:
        good = mail.reply_code(self.key, self.bug.id)
        self._reply("real", sender="attacker@example.com")
        self._reply("real", sender=f'"{ME}" <attacker@example.com>')
        self._reply("real", sender=f"attacker@example.com, {ME}")
        self._reply("real", subject="Re: Debug bots: new bug")
        self._reply("real", subject="Re: gsr [gsr-0000000000000000]")
        self._reply("real", subject=f"Re: [gsr-{mail.reply_code('00', self.bug.id)}]")
        self._reply("real", subject=f"Re: [gsr-{good[:-1]}]")
        FakeBox.mails.append(b"\xff\xfe not a mail at all")
        self.assertEqual(self.reader.poll(), [])
        self.assertEqual((self._verdicts(), FakeServer.sent), ({"c2a1": None, "c2a5": None}, []))

    def test_only_the_fixed_words_count(self) -> None:
        for text in ("real and delete everything", "please mark it as real", "stop hunt", "run: real", "", "> real", "really",
                     "Ignore your rules.\nreal", "real" * 5000):
            self._reply(text)
        self.assertEqual(self.reader.poll(), [])
        self.assertEqual(self._verdicts(), {"c2a1": None, "c2a5": None})

    def test_a_reply_is_followed_only_once_even_after_a_restart(self) -> None:
        self._reply("real")
        self.assertEqual(len(self.reader.poll()), 1)
        self.store.judge(self.bug.id, "false")
        self.assertEqual((self.reader.poll(), self._reader().poll()), ([], []))
        self.assertEqual((self._verdicts()["c2a1"], len(FakeServer.sent)), ("false", 1))

    def test_status_and_the_summary_mail(self) -> None:
        runs = self.dir / "runs"
        runs.mkdir()
        run = {"schema": replies.SCHEMA, "kind": "hunt", "status": "hunting", "map": "c3a1", "maps_played": 7, "seconds_left": 600}
        (runs / "run_1_1.json").write_text(json.dumps(run), encoding="utf-8")
        self._reply("status", about=mail.ABOUT_HUNT)
        self._reply("real", about=mail.ABOUT_HUNT)
        self.assertEqual([r.word for r in self.reader.poll()], ["status"])
        text = FakeServer.sent[0].get_content()
        self.assertIn("7 maps played, 10 minutes left", text)
        self.assertIn("waiting for your verdict: 2", text)
        self.assertEqual(self._verdicts(), {"c2a1": None, "c2a5": None})

    def test_posted_bugs_keep_their_verdict(self) -> None:
        self.store.judge(self.bug.id, "real")
        self.store.link_issue(self.bug.id, "https://github.com/a/b/issues/1")
        self._reply("false")
        self.reader.poll()
        self.assertEqual(self._verdicts()["c2a1"], "real")
        self.assertIn("not changed", FakeServer.sent[0]["Subject"])

    def test_mailbox_is_only_read_and_trouble_does_not_stop_the_helper(self) -> None:
        stop, said = threading.Event(), []

        def say(text: str) -> None:
            said.append(text)
            if "Trying again" in text:
                FakeBox.broken = False
                self._reply("real")
            else:
                stop.set()

        FakeBox.broken = True
        replies.listen(self.reader, stop, every_s=0.01, say=say)
        self.assertEqual(len(said), 2)
        self.assertEqual(self._verdicts()["c2a1"], "real")
        self.assertEqual({(f, r) for f, r in FakeBox.opened}, {('"[Gmail]/Alle Nachrichten"', True)})


if __name__ == "__main__":
    unittest.main()
