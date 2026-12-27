"""
Rank 3 — Deterministic Two-Layer Bug Watchdog Suite.

Layer 1 (Null & GPU): Physics, `PlayerMove`, platform carry, buttons, and NPC scripts.
Layer 2 (Render & HUD): False HDR emissive crates, missing scoped HUD quads, and model lifecycle.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from goldsrc_gym.types import (
    ActionCmd,
    BugFinding,
    ButtonMask,
    LocomotionFlags,
    Observation,
    OracleTelemetry,
)


# Counters of the engine: each one goes up by one for every crate, button or other thing with that problem
MAP_OBJECTS = (
    ("L1_CRATE_STUCK", "stuck_crate_count", "Crate did not move although there was room and the player pushed or pulled it"),
    ("L1_BROKEN_BUT_THERE", "broken_but_there_count", "Broken crate or glass still moved or blocked the way"),
    ("L1_BROKE_WRONGLY", "broke_wrongly_count", "Glass broke although the map says it is unbreakable"),
    ("L1_DID_NOT_BREAK", "did_not_break_count", "Crate or glass took no damage from five hits"),
    ("L1_DEAD_BUTTON", "dead_button_count", "Button or wheel worked, but the door, lift or bridge behind it did not move"),
    ("L1_MOVER_STOPPED", "stopped_mover_count", "Door, lift or train stood still on its way for three seconds"),
    ("L1_BUTTON_LEFT_BEHIND", "left_button_count", "Lift drove off without its button"),
)

# The first map of a new campaign. The first weapon lies some maps later
CAMPAIGN_START = "c0a0"


@dataclass(slots=True)
class WatchdogThresholds:
    max_all_solid_ticks: int = 8
    # Measured on five tram maps: at most 17 without a bug, over 100 with one
    max_platform_drift_ups: float = 40.0
    # The engine measures a slide over the last 25 ticks, so a jump key let go a moment ago still counts
    jump_key_ticks: int = 32
    # Nobody walks through three map changes in one second
    map_loop_changes: int = 3
    map_loop_ticks: int = 100
    max_unresponsive_use_streak: int = 50
    max_non_lamp_emissive_hdr: float = 4.0


class BugWatchdogSuite:
    """Evaluates deterministic Layer-1 and Layer-2 engine invariants per step."""

    def __init__(self, thresholds: WatchdogThresholds | None = None, *, enable_layer2: bool = True) -> None:
        self.thresholds = thresholds or WatchdogThresholds()
        self.enable_layer2 = bool(enable_layer2)
        self._prev_npc_tp = 0
        self._prev_npc_timeout = 0
        self._ticks_since_jump_key = 1 << 30
        self._objects: dict[str, tuple[str, int]] = {}  # rule: the map and its counter
        self._changes_seen = 0
        self._map_changes: deque[int] = deque(maxlen=self.thresholds.map_loop_changes)  # the ticks of the last map changes
        self._emitted_rules: set[tuple[str, str]] = set()

    def reset(self) -> None:
        self._prev_npc_tp = 0
        self._prev_npc_timeout = 0
        self._ticks_since_jump_key = 1 << 30
        self._objects.clear()
        self._changes_seen = 0
        self._map_changes.clear()
        self._emitted_rules.clear()

    def evaluate(
        self,
        obs: Observation,
        telemetry: OracleTelemetry,
        last_cmd: ActionCmd,
        active_taint: int,
    ) -> list[BugFinding]:
        findings: list[BugFinding] = []
        pos = (float(obs.origin_g[0]), float(obs.origin_g[1]), float(obs.origin_g[2]))
        ang = (float(obs.view_angles_deg[0]), float(obs.view_angles_deg[1]))

        def emit(rule_id: str, layer: int, severity: str, summary: str, **details: float | int | str) -> None:
            dedup_key = (telemetry.map_stem, rule_id)
            if dedup_key in self._emitted_rules:
                return
            self._emitted_rules.add(dedup_key)
            findings.append(
                BugFinding(
                    rule_id=rule_id,
                    layer=layer,
                    severity=severity,
                    summary=summary,
                    map_stem=telemetry.map_stem,
                    map_crc32=telemetry.map_crc32,
                    sim_tick=telemetry.total_sim_ticks,
                    origin_g=pos,
                    view_angles_deg=ang,
                    taint_flags=active_taint,
                    details=dict(details),
                )
            )

        # Layer 1 — Physics, Script & Entity Invariants
        if not (np.all(np.isfinite(obs.origin_g)) and np.all(np.isfinite(obs.velocity_g))) or telemetry.nan_or_inf_events > 0:
            emit(
                "L1_NAN_OR_INF",
                1,
                "critical",
                "Non-finite NaN/Inf state detected in player kinematics or world step",
                nan_events=telemetry.nan_or_inf_events,
            )

        if telemetry.npc_script_stuck_tp_count > self._prev_npc_tp:
            emit(
                "L1_NPC_SCRIPT_WARP",
                1,
                "high",
                "Scripted NPC triggered silent 1.5s stuck emergency teleport",
                stuck_teleports=telemetry.npc_script_stuck_tp_count,
            )
        self._prev_npc_tp = telemetry.npc_script_stuck_tp_count

        if telemetry.npc_script_timeout_count > self._prev_npc_timeout:
            emit(
                "L1_NPC_SCRIPT_TIMEOUT",
                1,
                "high",
                "Scripted sequence hit 15.0s forced timeout fallback",
                script_timeouts=telemetry.npc_script_timeout_count,
            )
        self._prev_npc_timeout = telemetry.npc_script_timeout_count

        if telemetry.all_solid_ticks == 0:
            # Free again. A player who was stuck for a moment can still run into a real trap later
            self._emitted_rules.discard((telemetry.map_stem, "L1_HULL_ALL_SOLID"))
        if telemetry.all_solid_ticks >= self.thresholds.max_all_solid_ticks:
            emit(
                "L1_HULL_ALL_SOLID",
                1,
                "high",
                "Player collision hull wedged in all_solid clipnode geometry",
                all_solid_ticks=telemetry.all_solid_ticks,
            )

        jump_key = bool(last_cmd.button_mask & int(ButtonMask.JUMP))
        self._ticks_since_jump_key = 0 if jump_key else self._ticks_since_jump_key + last_cmd.step_ticks
        # Three rules for three different causes, so one of them never hides another
        slide, lost = telemetry.platform_drift_speed_ups, telemetry.platform_jump_loss_ups
        if slide > self.thresholds.max_platform_drift_ups:
            if self._ticks_since_jump_key <= self.thresholds.jump_key_ticks:
                rule, summary = "L1_PLATFORM_SLIP_JUMP_KEY", "Player slid on a moving platform while the jump key was held"
            else:
                rule, summary = "L1_PLATFORM_SLIP", "Player slid on a moving platform without walking"
            emit(rule, 1, "high", summary, drift_ups=round(slide, 2))
        elif slide == 0.0:
            # Standing still again. The next slide may have another cause, at another place
            self._emitted_rules.discard((telemetry.map_stem, "L1_PLATFORM_SLIP"))
        if lost > self.thresholds.max_platform_drift_ups:
            emit("L1_PLATFORM_JUMP", 1, "high", "A jumping player lost the speed of the moving platform", lost_ups=round(lost, 2))

        for rule, counter, summary in MAP_OBJECTS:
            count = getattr(telemetry, counter)
            stem, before = self._objects.get(rule, (telemetry.map_stem, 0))
            self._objects[rule] = (telemetry.map_stem, count)
            if count > (before if stem == telemetry.map_stem else 0):
                # Another object, another alarm
                self._emitted_rules.discard((telemetry.map_stem, rule))
                emit(rule, 1, "high", summary, count=count)

        tick, changes, limits = telemetry.total_sim_ticks, telemetry.level_transition_count, self.thresholds
        if changes < self._changes_seen:  # a new game
            self._map_changes.clear()
        self._map_changes.extend([tick] * min(max(0, changes - self._changes_seen), limits.map_loop_changes))
        self._changes_seen = changes
        if len(self._map_changes) == limits.map_loop_changes and tick - self._map_changes[0] <= limits.map_loop_ticks:
            emit("L1_MAP_LOOP", 1, "critical", "The game keeps changing back and forth between two maps", changes=changes)

        if telemetry.map_stem == CAMPAIGN_START and changes == 0 and obs.owned_weapons_mask:
            emit("L1_ARMED_AT_START", 1, "high", "A new campaign starts with weapons", weapons=f"{obs.owned_weapons_mask:b}".count("1"))

        if telemetry.use_attempt_no_effect_streak >= self.thresholds.max_unresponsive_use_streak:
            emit(
                "L1_UNRESPONSIVE_USE",
                1,
                "medium",
                "Repeated +use attempts within interaction range caused zero state transitions",
                use_streak=telemetry.use_attempt_no_effect_streak,
            )

        # Layer 2 — Render, Material & HUD Invariants
        if self.enable_layer2:
            if telemetry.max_non_lamp_emissive_hdr > self.thresholds.max_non_lamp_emissive_hdr:
                emit(
                    "L2_FALSE_EMISSIVE_HDR",
                    2,
                    "medium",
                    "Non-lamp prop/crate surface emitted excessive HDR light (e.g. SandCrt* substring match)",
                    max_emissive_hdr=round(telemetry.max_non_lamp_emissive_hdr, 2),
                )

            is_scoped = bool(obs.locomotion_flags & int(LocomotionFlags.IS_SCOPED))
            if is_scoped and telemetry.hud_scope_quads_drawn == 0:
                emit(
                    "L2_MISSING_SCOPE_HUD",
                    2,
                    "medium",
                    "Weapon is zoomed/scoped but zero sniper scope sprite quads were rendered",
                    hud_scope_quads=0,
                )

            if telemetry.unexpected_vanished_weapons > 0 or telemetry.premature_culled_corpses > 0:
                emit(
                    "L2_PREMATURE_MODEL_LOSS",
                    2,
                    "medium",
                    "Dropped weapon or corpse model disappeared prematurely mid-round",
                    vanished_weapons=telemetry.unexpected_vanished_weapons,
                    premature_corpses=telemetry.premature_culled_corpses,
                )

        return findings
