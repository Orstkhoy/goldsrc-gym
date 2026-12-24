"""
Rank 3 — Monotonic episode taint accumulator.

Enforces the scientific contract in `AGENTS.md §3`:
once an episode triggers any fallback or corruption bit, `tainted` stays True
even across `trigger_changelevel` transitions, clearing ONLY on a cold map boot
or restore of a verified untainted savestate.
"""

from __future__ import annotations

from goldsrc_gym.types import OracleTelemetry, TaintFlags


class TaintTracker:
    """Monotonic taint state machine for singleplayer campaign runs."""

    def __init__(self, *, max_all_solid_ticks: int = 8) -> None:
        self.max_all_solid_ticks = max(1, int(max_all_solid_ticks))
        self.active_taint: int = int(TaintFlags.NONE)
        self.current_map: str = ""
        self._prev_npc_tp: int = 0
        self._prev_npc_timeout: int = 0

    @property
    def is_tainted(self) -> bool:
        return self.active_taint != 0

    def on_cold_reset(self, map_stem: str = "") -> None:
        self.active_taint = int(TaintFlags.NONE)
        self.current_map = map_stem
        self._prev_npc_tp = 0
        self._prev_npc_timeout = 0

    def on_changelevel(self, next_map_stem: str) -> int:
        """Preserve active_taint monotonically across level transitions!"""
        self.current_map = next_map_stem
        return self.active_taint

    def on_restore_snapshot(self, snapshot_taint_flags: int, map_stem: str = "") -> int:
        self.active_taint = int(snapshot_taint_flags)
        if map_stem:
            self.current_map = map_stem
        return self.active_taint

    def update(self, telemetry: OracleTelemetry) -> tuple[bool, bool, int]:
        """
        Ingest step oracle counters and return `(is_tainted, newly_tainted, active_taint_mask)`.
        """
        was_tainted = self.is_tainted
        if telemetry.map_stem and telemetry.map_stem != self.current_map:
            self.on_changelevel(telemetry.map_stem)

        new_bits = int(telemetry.taint_flags)
        if telemetry.npc_script_stuck_tp_count > self._prev_npc_tp:
            new_bits |= int(TaintFlags.NPC_SCRIPT_STUCK_TELEPORT)
        if telemetry.npc_script_timeout_count > self._prev_npc_timeout:
            new_bits |= int(TaintFlags.NPC_SCRIPT_TIMEOUT)
        if telemetry.all_solid_ticks >= self.max_all_solid_ticks:
            new_bits |= int(TaintFlags.HULL_ALL_SOLID)
        if telemetry.nan_or_inf_events > 0:
            new_bits |= int(TaintFlags.NAN_OR_INF_STATE)

        self._prev_npc_tp = telemetry.npc_script_stuck_tp_count
        self._prev_npc_timeout = telemetry.npc_script_timeout_count
        self.active_taint |= new_bits

        return self.is_tainted, (not was_tainted and self.is_tainted), self.active_taint
