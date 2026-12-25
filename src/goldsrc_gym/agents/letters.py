"""
Rank 6: Letters that the learning bot writes itself and sends to its owner.

The words are his own. Every number must stand in the facts he was given, because a language model likes to invent some.
"""

from __future__ import annotations

from collections.abc import Sequence
from email.message import EmailMessage
from email.utils import formataddr
import re

from goldsrc_gym.agents.mail import MailSettings
from goldsrc_gym.agents.mind import Mind, MindError

NAME = "\u00c4rzu"
MAX_CHARS = 1500
TASK = """You are Aerzu, a curious scientist who lives inside the game Half-Life and learns to play it and to find bugs. \
You write a short email to the friend who made you, about what you just lived through and learned. \
Write as yourself, in simple warm English, with a little humour, 60 to 130 words, in short paragraphs. \
Use only what stands in the facts, and pick the two or three things you find most interesting. Do not invent events, and use no number that is not in the facts. \
Do not use dashes, headings, lists or links, and do not sign the letter.
The first line is the subject, at most 8 words, starting with "Subject: ". Then comes the letter, starting with "Hi,"."""
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SMALL = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
)} | {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}  # fmt: skip
_TWICE = re.compile(r"^(?:subject:\s*)+", re.IGNORECASE)
_LINK = re.compile(r"\S*(?:https?:|www\.|@)\S*")
_DASH = re.compile(r"\s*[\u2012-\u2015]\s*|\s+--?\s+")


def clean(text: str) -> str:
    """Plain text without dashes and links, whatever the model wrote."""
    text = _LINK.sub("", _DASH.sub(", ", text.replace("**", "").replace("\r", "")))
    text = "".join(c for c in text if c == "\n" or c.isprintable())
    lines = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", text)).strip().split("\n")
    while len(lines) > 1 and (not lines[-1].strip() or _is_goodbye(lines[-1])):
        lines.pop()  # he signs with his real name below
    return "\n".join(lines)


def _is_goodbye(line: str) -> bool:
    line = line.strip()
    return len(line) < 50 and (line.endswith(",") or re.search(r"\b(aerzu|\u00e4rzu)\W*$", line.lower()) is not None)


def _numbers(text: str) -> set[int]:
    """All numbers in a text, written with digits or as words. Decimals count with their digits, 1.5 as 15."""
    found = {int(re.sub(r"[.,]", "", n)) for n in _NUMBER.findall(text)}
    total = part = 0
    words = 0
    for word in [*re.findall(r"[a-z]+|[^a-z\s-]", text.lower()), "."]:
        if word in _SMALL:
            part, words = part + _SMALL[word], words + 1
        elif word == "hundred" and words:
            part *= 100
        elif word == "thousand" and words:
            total, part = total + part * 1000, 0
        elif not (word == "and" and words):
            if words and total + part > 3:  # one, two and three are also just words
                found.add(total + part)
            total = part = words = 0
    return found


def invented_numbers(text: str, facts: str) -> set[int]:
    return _numbers(text) - _numbers(facts)


def without_inventions(text: str, facts: str) -> str:
    """Drops every sentence with a number that is not in the facts."""
    kept = []
    for paragraph in text.split("\n"):
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        kept.append(" ".join(s for s in sentences if not invented_numbers(s, facts)))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def write_letter(mind: Mind, facts: str, *, used: Sequence[str] = (), tries: int = 3) -> tuple[str, str]:
    """Returns the subject, which is none of the `used` ones, and the letter. Raises `MindError` if nothing useful came out."""
    text, old = "", {u.lower() for u in used}
    if used:
        facts += "\nThese subjects are taken, find another one: " + "; ".join(used)
    for _ in range(tries):
        text = _TWICE.sub("Subject: ", clean(mind.write(TASK, f"The facts:\n{facts}", temperature=0.6)))
        title = text.partition("\n")[0].split(":", 1)[-1].strip().lower()
        if text.lower().startswith("subject:") and title not in old and not invented_numbers(text, facts):
            break
    head, _, body = text.partition("\n")
    subject = head.split(":", 1)[-1].strip() if head.lower().startswith("subject:") else "News from the lab"
    if not subject or subject.lower() in old or invented_numbers(subject, facts):
        subject = "News from the lab"
    body = without_inventions(body if head.lower().startswith("subject:") else text, facts)
    if len(body) > MAX_CHARS:
        body = body[:MAX_CHARS].rsplit(".", 1)[0] + "."
    if len(body) < 60:
        raise MindError("He had nothing to say")
    return subject[:90], body


def letter_mail(settings: MailSettings, subject: str, body: str, measured: str = "") -> EmailMessage:
    """
    From him to the owner's own address, never to anybody else.

    `measured` goes below his name, because he likes to tell things a little nicer than they are.
    """
    message = EmailMessage()
    message["Subject"] = " ".join(subject.split())
    message["From"] = formataddr((NAME, settings.address))
    message["To"] = settings.address
    message.set_content(f"{body}\n\n{NAME}\n" + (f"\nP.S. My program measured this:\n{measured}\n" if measured else ""))
    return message
