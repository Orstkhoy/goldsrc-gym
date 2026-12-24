"""
Rank 6 — Taint-Gated `Go-Explore` Frontier Savestate Pool.

Archives novel spatial/trigger milestones strictly when `tainted == False` so
silent engine cheats (`1.5s` stuck-NPC teleports, hull traps) never pollute
the curriculum frontier.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(slots=True)
class FrontierCellEntry:
    cell_key: int
    snapshot_bytes: bytes
    map_stem: str
    progress_score: float = 0.0
    visit_count: int = 1


class GoExploreFrontierPool:
    """Novelty & progress-weighted savestate archive with strict taint quarantine."""

    def __init__(self, *, max_entries: int = 1024, seed: int = 42) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = int(max_entries)
        self._rng = np.random.default_rng(seed)
        self._entries: dict[int, FrontierCellEntry] = {}
        self.quarantined_rejections: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def try_archive(
        self,
        *,
        cell_key: int,
        snapshot_bytes: bytes,
        tainted: bool,
        map_stem: str = "proc_gym",
        progress_score: float = 0.0,
    ) -> bool:
        if tainted:
            self.quarantined_rejections += 1
            return False
        if not snapshot_bytes:
            return False

        key = int(cell_key)
        existing = self._entries.get(key)
        if existing is not None:
            if progress_score > existing.progress_score:
                existing.snapshot_bytes = snapshot_bytes
                existing.progress_score = float(progress_score)
            return False

        if len(self._entries) >= self.max_entries:
            # Evict highest-visit lowest-progress entry
            victim_key = min(
                self._entries,
                key=lambda k: (self._entries[k].progress_score / (1.0 + self._entries[k].visit_count)),
            )
            del self._entries[victim_key]

        self._entries[key] = FrontierCellEntry(
            cell_key=key,
            snapshot_bytes=snapshot_bytes,
            map_stem=map_stem,
            progress_score=float(progress_score),
            visit_count=1,
        )
        return True

    def sample_frontier(self) -> FrontierCellEntry:
        if not self._entries:
            raise LookupError("GoExploreFrontierPool is empty")
        items = list(self._entries.values())
        weights = np.array(
            [(1.0 + max(0.0, e.progress_score)) / math.sqrt(1.0 + e.visit_count) for e in items],
            dtype=np.float64,
        )
        probs = weights / np.sum(weights)
        idx = int(self._rng.choice(len(items), p=probs))
        chosen = items[idx]
        chosen.visit_count += 1
        return chosen
