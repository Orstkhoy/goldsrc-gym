"""
Rank 6: Understands a few fixed one-word replies to the bots' own mails, and nothing else.

A reply counts only if it comes from the user's own address, carries the secret code of the mail it answers, and its
first line is one of `WORDS`. The mailbox is opened read-only, and only such replies are ever looked at.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
import email
from email.message import EmailMessage
import email.policy
from email.utils import parseaddr
import hmac
import html
import imaplib
import json
import pathlib
import re
import smtplib
import ssl
import threading
from typing import Any

from goldsrc_gym.agents import mail
from goldsrc_gym.envs.bug_store import BugReport, BugStore
from goldsrc_gym.envs.live_run import SCHEMA, default_runs_dir, read_json

WORDS = {"real": "real", "real bug": "real", "false": "false", "false alarm": "false", "undo": "undo", "status": "status"}
MAX_BYTES = 40_000
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_CODE = re.compile(r"\[gsr-([0-9a-f]{16})\]")


@dataclass(frozen=True, slots=True)
class Reply:
    id: str
    code: str
    word: str


def read_reply(raw: bytes, own_address: str) -> Reply | None:
    """The reply in a mail, or None if it is anything else."""
    message = email.message_from_bytes(raw, policy=email.policy.default)
    assert isinstance(message, EmailMessage)
    code = _CODE.search(str(message.get("Subject", "")))
    senders = message.get_all("From", [])
    if code is None or len(senders) != 1 or parseaddr(str(senders[0]))[1].lower() != own_address.lower():
        return None
    body = message.get_body(preferencelist=("plain", "html"))
    if body is None:
        return None
    try:
        text = str(body.get_content())
    except (LookupError, ValueError):  # a character set that does not exist
        return None
    if body.get_content_subtype() == "html":
        text = html.unescape(re.sub(r"<[^>]*>", "\n", text))
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    word = WORDS.get(first.rstrip(".!").strip().lower())
    return None if word is None else Reply(str(message.get("Message-ID", "")), code.group(1), word)


def status_lines(store: BugStore, runs_dir: pathlib.Path | None = None) -> list[str]:
    bugs = store.all()
    waiting = [b for b in bugs if b.verdict is None]
    lines = [f"Proven bugs: {len(bugs)}, waiting for your verdict: {len(waiting)}."]
    lines += [f"- {b.title} on {b.map}" for b in waiting]
    files = sorted((runs_dir or default_runs_dir()).glob("run_*.json"), key=lambda p: p.name, reverse=True)
    run = next((r for p in files[:8] if (r := read_json(p)) is not None and r.get("schema") == SCHEMA), None)
    if run is None or run.get("status") == "finished":
        return ["No hunt or training is running.", "", *lines]
    about = f"Running: {run.get('kind', 'training')}, {run['status']}, on {run.get('map', '?')}."
    if run.get("kind") == "hunt":
        about += f" {run.get('maps_played', 0)} maps played, {run.get('seconds_left', 0) / 60:.0f} minutes left."
    return [about, "", *lines]


def answer(reply: Reply, settings: mail.MailSettings, key: str, store: BugStore) -> EmailMessage | None:
    """Do what the reply says and return a confirmation, or None if its code is not from one of our mails."""

    def fits(about: str) -> bool:
        return hmac.compare_digest(reply.code, mail.reply_code(key, about))

    bug: BugReport | None = next((b for b in store.all() if fits(b.id)), None)
    if bug is None and not fits(mail.ABOUT_HUNT):
        return None
    if reply.word == "status":
        return mail.note(settings, "Debug bots: status", status_lines(store), about=mail.ABOUT_HUNT)
    if bug is None:
        return None
    if bug.issue_url is not None:
        return mail.note(settings, f"Debug bots: {bug.map} not changed", ["This bug is already an issue on GitHub."], about=bug.id)
    store.judge(bug.id, None if reply.word == "undo" else reply.word)
    now = {"real": "marked as real", "false": "marked as a false alarm", "undo": "waiting for your verdict again"}[reply.word]
    left = sum(b.verdict is None for b in store.all())
    return mail.note(
        settings, f"Debug bots: {bug.map} is {now}", [f"Done. {bug.title} on {bug.map} is {now}.", f"Still to judge: {left}"],
        about=bug.id,
    )


class ReplyReader:
    """Looks for new replies. Remembers which ones it has already followed, also after a restart."""

    def __init__(self, settings: mail.MailSettings, password: str, key: str, store: BugStore, seen_path: pathlib.Path) -> None:
        self.settings = settings
        self.key = key
        self.store = store
        self.seen_path = seen_path
        self._password = password
        self._box: Any = None
        self._looked: set[bytes] = set()
        try:
            self._seen: list[str] = list(json.loads(seen_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            self._seen = []

    def close(self) -> None:
        box, self._box = self._box, None
        if box is not None:
            try:
                box.logout()
            except (OSError, imaplib.IMAP4.error):
                pass

    def _open(self) -> Any:
        if self._box is None:
            host = self.settings.host.replace("smtp.", "imap.", 1)
            box = imaplib.IMAP4_SSL(host, 993, ssl_context=ssl.create_default_context(), timeout=30)
            box.login(self.settings.address, self._password.replace(" ", "").replace("\u00a0", ""))
            self._box, self._looked = box, set()
        # Opening it again shows new mail. A reply to oneself is not always in the inbox, so take the folder with all mail
        _, folders = self._box.list()
        names = [f.decode("utf-8", "replace") for f in folders or [] if isinstance(f, bytes)]
        everything = next((n.rsplit(' "', 1)[-1].rstrip('"') for n in names if "\\All" in n and ' "' in n), "INBOX")
        status, _ = self._box.select(f'"{everything}"', readonly=True)
        if status != "OK":
            raise imaplib.IMAP4.error("the mailbox cannot be opened")
        return self._box

    def poll(self) -> list[Reply]:
        """Follow all new replies and confirm each one by mail."""
        box = self._open()
        day = date.today() - timedelta(days=2)
        since = f"{day.day:02d}-{_MONTHS[day.month - 1]}-{day.year}"
        _, found = box.uid("SEARCH", "SINCE", since, "FROM", f'"{self.settings.address}"', "SUBJECT", '"gsr"')
        done = []
        for uid in (found[0] or b"").split() if found else []:
            if uid in self._looked:
                continue
            _, parts = box.uid("FETCH", uid, f"(BODY.PEEK[]<0.{MAX_BYTES}>)")
            raw = next((p[1] for p in parts or [] if isinstance(p, tuple)), b"")
            self._looked.add(uid)
            reply = read_reply(raw, self.settings.address)
            if reply is None or not reply.id or reply.id in self._seen:
                continue
            confirmation = answer(reply, self.settings, self.key, self.store)
            if confirmation is None:
                continue
            self._remember(reply.id)
            done.append(reply)
            mail.send(confirmation, self.settings, self._password)
        return done

    def _remember(self, message_id: str) -> None:
        self._seen = [*self._seen, message_id][-500:]
        self.seen_path.parent.mkdir(parents=True, exist_ok=True)
        self.seen_path.write_text(json.dumps(self._seen), encoding="utf-8")


def listen(reader: ReplyReader, stop: threading.Event, *, every_s: float = 30.0, say: Callable[[str], None] = print) -> None:
    """Check for replies until `stop` is set. Goes on after network trouble, with longer breaks."""
    trouble = 0
    while not stop.is_set():
        try:
            for reply in reader.poll():
                say(f"[MAIL] Followed a reply: {reply.word}")
            trouble = 0
        except (OSError, imaplib.IMAP4.error, smtplib.SMTPException) as exc:
            reader.close()
            trouble += 1
            say(f"[MAIL] Replies cannot be read right now ({type(exc).__name__}). Trying again")
        stop.wait(every_s * min(2**trouble, 20))
    reader.close()
