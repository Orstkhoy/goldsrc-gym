"""
Rank 3 — Zeller `ddmin` Delta-Debugging Action Trace Bisector.

Given a long exploratory `ActionCmd` trace that reproduces an engine bug from a
clean checkpoint, reduces it to a 1-minimal action sequence for compact bug reports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from goldsrc_gym.types import ActionCmd


def bisect_action_trace(
    trace: Sequence[ActionCmd],
    reproduces_bug: Callable[[list[ActionCmd]], bool],
    *,
    max_evaluations: int = 256,
) -> list[ActionCmd]:
    """
    Shrink `trace` using Zeller's `ddmin` algorithm while `reproduces_bug(candidate)` holds.
    """
    current = list(trace)
    if len(current) <= 1:
        return current

    evals = 0

    def test(candidate: list[ActionCmd]) -> bool:
        nonlocal evals
        if not candidate or evals >= max_evaluations:
            return False
        evals += 1
        return bool(reproduces_bug(candidate))

    n = 2
    while len(current) >= 2 and evals < max_evaluations:
        chunk_len = max(1, len(current) // n)
        chunks: list[list[ActionCmd]] = [
            current[i : i + chunk_len] for i in range(0, len(current), chunk_len)
        ]
        actual_n = len(chunks)
        reduced = False

        # 1. Try reducing straight to a single chunk
        for ch in chunks:
            if test(ch):
                current = ch
                n = 2
                reduced = True
                break
        if reduced:
            continue

        # 2. Try removing one chunk (complement)
        if actual_n >= 2:
            for idx in range(actual_n):
                complement = [cmd for j, ch in enumerate(chunks) if j != idx for cmd in ch]
                if test(complement):
                    current = complement
                    n = max(actual_n - 1, 2)
                    reduced = True
                    break
        if reduced:
            continue

        if actual_n >= len(current):
            break
        n = min(len(current), actual_n * 2)

    return current
