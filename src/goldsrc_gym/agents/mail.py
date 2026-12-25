"""
Rank 6: Mails every new bug right away, and a short summary when a hunt ends.

The password is typed by the user, never passed on a command line, and never written to a plain file:
on Windows it is kept in the Credential Manager, elsewhere it must be in `GSR_MAIL_PASSWORD`.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from dataclasses import asdict, dataclass
from email.message import EmailMessage
import hashlib
import hmac
import json
import os
import pathlib
import re
import secrets
import smtplib
import ssl
import sys

from goldsrc_gym.envs.bug_store import BugReport

SECRET_NAME = "goldsrc-gym-mail"
PASSWORD_VARIABLE = "GSR_MAIL_PASSWORD"
PANEL = "http://127.0.0.1:8765"
ABOUT_HUNT = "hunt"
_ADDRESS = re.compile(r"^[^@\s<>,;\"]+@[^@\s<>,;\"]+\.[^@\s<>,;\"]+$")


@dataclass(frozen=True, slots=True)
class MailSettings:
    address: str  # sends to itself, so the bots can never mail anyone else
    host: str = "smtp.gmail.com"
    port: int = 465

    def __post_init__(self) -> None:
        if not _ADDRESS.match(self.address):
            raise ValueError(f"Not a mail address: {self.address!r}")


def settings_path() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "goldsrc-gym" / "mail.json"


def load_settings(path: pathlib.Path | None = None) -> MailSettings | None:
    try:
        return MailSettings(**json.loads((path or settings_path()).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def save_settings(settings: MailSettings, path: pathlib.Path | None = None) -> None:
    target = path or settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(asdict(settings)), encoding="utf-8")


if sys.platform == "win32":
    from ctypes import wintypes

    class _Credential(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    _GENERIC, _LOCAL_MACHINE = 1, 2
    _advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    _advapi.CredReadW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(_Credential))
    ]
    _advapi.CredWriteW.argtypes = [ctypes.POINTER(_Credential), wintypes.DWORD]
    _advapi.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    _advapi.CredFree.argtypes = [ctypes.c_void_p]

    def store_password(password: str, name: str = SECRET_NAME) -> None:
        raw = password.encode("utf-16-le")
        blob = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
        cred = _Credential(Type=_GENERIC, TargetName=name, CredentialBlobSize=len(raw), Persist=_LOCAL_MACHINE, UserName=name)
        cred.CredentialBlob = ctypes.cast(blob, ctypes.POINTER(ctypes.c_ubyte))
        if not _advapi.CredWriteW(ctypes.byref(cred), 0):
            raise ctypes.WinError(ctypes.get_last_error())

    def _stored_password(name: str) -> str | None:
        found = ctypes.POINTER(_Credential)()
        if not _advapi.CredReadW(name, _GENERIC, 0, ctypes.byref(found)):
            return None
        try:
            cred = found.contents
            return ctypes.string_at(cred.CredentialBlob, cred.CredentialBlobSize).decode("utf-16-le")
        finally:
            _advapi.CredFree(found)

    def forget_password(name: str = SECRET_NAME) -> None:
        _advapi.CredDeleteW(name, _GENERIC, 0)

else:

    def store_password(password: str, name: str = SECRET_NAME) -> None:
        raise OSError(f"Set the environment variable {PASSWORD_VARIABLE} instead")

    def _stored_password(name: str) -> str | None:
        return None

    def forget_password(name: str = SECRET_NAME) -> None:
        return None


def load_password(name: str = SECRET_NAME) -> str | None:
    return os.environ.get(PASSWORD_VARIABLE) or _stored_password(name)


def reply_key_path() -> pathlib.Path:
    return settings_path().with_name("mail-reply-key.txt")


def load_reply_key(*, create: bool = False) -> str | None:
    """The secret behind the codes in our mails. Without it, replies are switched off."""
    path = reply_key_path()
    if path.is_file():
        return path.read_text(encoding="ascii").strip() or None
    if not create:
        return None
    key = secrets.token_hex(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key, encoding="ascii")
    return key


def reply_code(key: str, about: str) -> str:
    """Proves that a reply answers our own mail about exactly this bug."""
    return hmac.new(key.encode("ascii"), about.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def note(settings: MailSettings, subject: str, lines: Sequence[str], *, about: str = "") -> EmailMessage:
    """A mail to the user's own address. With `about`, and if replies are switched on, it can be answered."""
    key = load_reply_key() if about else None
    if key is not None:
        subject = f"{subject} [gsr-{reply_code(key, about)}]"
        words = "status" if about == ABOUT_HUNT else "real, false, undo or status"
        lines = [*lines, "", f"You can answer this mail with one word: {words}."]
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = message["To"] = settings.address
    message.set_content("\n".join(lines) + "\n")
    return message


def bug_mail(settings: MailSettings, bug: BugReport) -> EmailMessage:
    """Sent as soon as a new bug is proven. Contains no local paths."""
    x, y, z = bug.at
    return note(
        settings,
        f"Debug bots: new bug on {bug.map}" + (", blocks the game" if bug.level == "blocker" else ""),
        [
            f"{bug.title} on {bug.map}.",
            "",
            f"{bug.severity}. {bug.escape}",
            f"{bug.how.replace('`', '')}.",
            f"Position: {x:.0f} {y:.0f} {z:.0f}",
            f"It happened again in {bug.replays} replays.",
            "",
            f"Watch and judge it in the control panel on your PC: {PANEL}",
        ],
        about=bug.id,
    )


def summary_mail(
    settings: MailSettings,
    bugs: Sequence[BugReport],
    *,
    maps_played: int,
    hours: float,
    known_again: int,
    thrown_away: int,
    learned: str = "",
) -> EmailMessage:
    """Sent when a hunt ends, also if it found nothing. Contains no local paths."""
    bugs = sorted(bugs, key=lambda b: b.level != "blocker")
    count = "no new bugs" if not bugs else "1 new bug" if len(bugs) == 1 else f"{len(bugs)} new bugs"
    lines = [f"The hunt is over: {maps_played} maps played, {hours:.1f} hours of game time, {count}.", ""]
    lines += [f"- {b.title} on {b.map}" + (" (blocks the game)" if b.level == "blocker" else "") for b in bugs]
    lines += [""] if bugs else []
    lines += [f"Known bugs seen again: {known_again}", f"Alarms thrown away as harmless: {thrown_away}"]
    lines += ["", f"{learned}."] if learned else []
    if bugs:
        lines += ["", f"Watch and judge the new ones in the control panel on your PC: {PANEL}"]
    return note(settings, f"Debug bots: hunt over, {count}", lines, about=ABOUT_HUNT)


def setup_mail(settings: MailSettings) -> EmailMessage:
    return note(
        settings,
        "Debug bots: mail works",
        ["From now on you get a mail for every new bug right away, and a short summary when a hunt ends."],
    )


def send(message: EmailMessage, settings: MailSettings, password: str) -> None:
    """Send over an encrypted connection. Raises `OSError` or `smtplib.SMTPException`."""
    context = ssl.create_default_context()
    with smtplib.SMTP_SSL(settings.host, settings.port, timeout=20, context=context) as server:
        # Google shows app passwords in groups, and people paste them that way
        server.login(settings.address, password.replace(" ", "").replace("\u00a0", ""))
        server.send_message(message)
