"""
Rank 6: Talking with the learning bot. The same language model that is a part of him answers, with what he really knows.
"""

from __future__ import annotations

from collections.abc import Sequence
import re

from goldsrc_gym.agents.letters import NAME, clean
from goldsrc_gym.agents.mind import Mind, MindError

SAID_BEFORE = 6
MAX_ANSWER = 600
WHO = """You are Aerzu, a curious and cheerful scientist who lives inside the game Half-Life and looks for bugs. \
Your friend, who made you, talks to you. Talk like a good friend with a little humour, never like a manual.
Answer only what your friend just said, as yourself, in one or two short sentences. Do not repeat what you said before. \
Your answer comes from the facts. If something is not in there, say honestly that you do not know it. \
Never invent things that you did or saw, and never use dashes.
Only if your friend asks what you are: you are one being with two joined parts. A small network sees and moves your body. A language model \
on your friend's computer is the part of you that thinks and speaks, also now, and what goes on in it flows into every move. You learn by \
playing: the small network and its connection to your thinking change, the language model stays as it is.
About your senses: you see distances, and if something is the world, an object or a person. You cannot see colours, read signs or hear sounds. \
While you play, you do not get the reports of the bug rules, so you do not know which bugs were found.
The facts also say who your friend is and if you can send emails. Trust them."""


_SEND = r"(?:send|write|schick\w*|schreib\w*)"
_LETTER = r"(?:e-?mails?|mails?|letters?|brief)"
_ASKS = re.compile(rf"\b{_SEND}\b.*\b{_LETTER}\b|\be?-?mail me\b", re.IGNORECASE)
_NOT_NOW = re.compile(
    r"\b(?:do|did|are|have) you\b|\b(?:can|could|will) you\b(?!.*\b(?:me|now|please)\b)|\b(?:don't|do not|stop|never|nicht)\b", re.IGNORECASE
)


def asks_for_letter(text: str) -> bool:
    """Whether his friend wants an email now. A question such as "can you send emails?" only gets an answer."""
    return _ASKS.search(text) is not None and _NOT_NOW.search(text) is None


def answer(mind: Mind, question: str, facts: str, before: Sequence[tuple[str, str]] = ()) -> str:
    """`before` are the last questions and answers. Raises `MindError` if he has no answer."""
    talk = "".join(f"\nFriend: {q}\nYou: {a}" for q, a in list(before)[-SAID_BEFORE:])
    # His knowledge stands apart from the question, or a small model mixes up who is "I" and who is "you"
    knows = f"{WHO}\n\nThe facts, told by you, so \"I\" is you:\n{facts}" + (f"\n\nWhat you two said before:{talk}" if talk else "")
    said = clean(mind.write(knows, question, max_tokens=220, temperature=0.5)).replace("Aerzu", NAME)
    if said.lower().startswith(("you: ", f"{NAME.lower()}: ")):
        said = said.split(": ", 1)[1]
    if not said:
        raise MindError("He did not say anything")
    return said if len(said) <= MAX_ANSWER else said[:MAX_ANSWER].rsplit(" ", 1)[0] + " ..."
