"""
Rank 0 — Core pure dataclasses, bitflags, and constants for `goldsrc-gym`.

This module sits at the root of the acyclic dependency graph and must NEVER
import any other `goldsrc_gym.*` submodule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag
import numpy as np

RAY_H = 36
RAY_W = 64
RGB_H = 120
RGB_W = 160
RGB_C = 3

DEFAULT_FIXED_DT = 0.01
DEFAULT_FRAME_SKIP = 4


class SlotFlags(IntFlag):
    NONE = 0
    HAS_RAYGRID = 1 << 0
    HAS_RGB = 1 << 1
    EPISODE_DONE = 1 << 2
    MILESTONE_REACHED = 1 << 3
    WORKER_READY = 1 << 4
    CAN_PLACE = 1 << 5


class ButtonMask(IntFlag):
    NONE = 0
    ATTACK1 = 1 << 0
    JUMP = 1 << 1
    DUCK = 1 << 2
    FORWARD = 1 << 3
    BACK = 1 << 4
    USE = 1 << 5
    LEFT = 1 << 6
    RIGHT = 1 << 7
    ATTACK2 = 1 << 8
    RELOAD = 1 << 9
    SPRINT = 1 << 10
    FLASHLIGHT = 1 << 11


class LocomotionFlags(IntFlag):
    NONE = 0
    ON_GROUND = 1 << 0
    DUCKING = 1 << 1
    ON_LADDER = 1 << 2
    IN_WATER = 1 << 3
    HAS_SUIT = 1 << 4
    HAS_LONGJUMP = 1 << 5
    IS_SCOPED = 1 << 6
    ON_MOVING_PLATFORM = 1 << 7


class TaintFlags(IntFlag):
    """Monotonic engine taint bits (persist across trigger_changelevel!)."""

    NONE = 0
    NPC_SCRIPT_STUCK_TELEPORT = 1 << 0
    NPC_SCRIPT_TIMEOUT = 1 << 1
    HULL_ALL_SOLID = 1 << 2
    NAN_OR_INF_STATE = 1 << 3
    OUT_OF_WORLD = 1 << 4
    FORCED_NOCLIP_OR_CHEAT = 1 << 5


@dataclass(slots=True)
class ActionCmd:
    """Single agent decision command (executed over `step_ticks` 100 Hz physics ticks)."""

    forward_move: float = 0.0
    side_move: float = 0.0
    up_move: float = 0.0
    delta_yaw_deg: float = 0.0
    delta_pitch_deg: float = 0.0
    button_mask: int = 0
    weapon_select: int = 0
    step_ticks: int = DEFAULT_FRAME_SKIP
    fixed_dt: float = DEFAULT_FIXED_DT

    def clamped(self) -> ActionCmd:
        return ActionCmd(
            forward_move=float(np.clip(self.forward_move, -1.0, 1.0)),
            side_move=float(np.clip(self.side_move, -1.0, 1.0)),
            up_move=float(np.clip(self.up_move, -1.0, 1.0)),
            delta_yaw_deg=float(np.clip(self.delta_yaw_deg, -45.0, 45.0)),
            delta_pitch_deg=float(np.clip(self.delta_pitch_deg, -30.0, 30.0)),
            button_mask=int(self.button_mask) & 0xFFFF,
            weapon_select=int(self.weapon_select) & 0xFF,
            step_ticks=max(1, int(self.step_ticks)),
            fixed_dt=float(self.fixed_dt) if self.fixed_dt > 0.0 else DEFAULT_FIXED_DT,
        )


@dataclass(slots=True)
class Observation:
    """Fair human-like sensory observation exposed to RL policies (zero hidden QA counters!)."""

    origin_g: np.ndarray  # float32 (3,)
    velocity_g: np.ndarray  # float32 (3,)
    view_angles_deg: np.ndarray  # float32 (2,)
    health: int
    armor: int
    active_clip: int
    active_reserve: int
    active_weapon_id: int
    owned_weapons_mask: int
    locomotion_flags: int
    damage_dir_rad: float
    damage_amount: float
    sound_tokens: np.ndarray  # uint32 (4,)
    ray_depth_q16: np.ndarray  # uint16 (36, 64)
    ray_mat_entity: np.ndarray  # uint8 (36, 64)
    ray_luminance_q8: np.ndarray  # uint8 (36, 64)
    rgb_160x120: np.ndarray | None = None  # optional uint8 (120, 160, 3)


@dataclass(slots=True)
class OracleTelemetry:
    """Oracle-only engine health & invariant telemetry (never passed into RL policies!)."""

    map_stem: str = "proc_gym"
    map_crc32: int = 0
    total_sim_ticks: int = 0
    spatial_cell_hash: int = 0
    taint_flags: int = 0
    level_transition_count: int = 0
    npc_script_stuck_tp_count: int = 0
    npc_script_timeout_count: int = 0
    all_solid_ticks: int = 0
    nan_or_inf_events: int = 0
    use_attempt_no_effect_streak: int = 0
    platform_drift_speed_ups: float = 0.0
    max_non_lamp_emissive_hdr: float = 0.0
    hud_scope_quads_drawn: int = 1
    active_dropped_weapon_models: int = 0
    unexpected_vanished_weapons: int = 0
    premature_culled_corpses: int = 0
    interaction_count: int = 0
    items_taken_count: int = 0
    platform_jump_loss_ups: float = 0.0
    # Different crates, breakable brushes, buttons and doors since the map was loaded
    stuck_crate_count: int = 0
    broken_but_there_count: int = 0
    broke_wrongly_count: int = 0
    did_not_break_count: int = 0
    dead_button_count: int = 0
    stopped_mover_count: int = 0
    left_button_count: int = 0


@dataclass(slots=True)
class BugFinding:
    """Structured deterministic bug finding emitted by Layer-1 or Layer-2 watchdogs."""

    rule_id: str
    layer: int
    severity: str
    summary: str
    map_stem: str
    map_crc32: int
    sim_tick: int
    origin_g: tuple[float, float, float]
    view_angles_deg: tuple[float, float]
    taint_flags: int
    details: dict[str, float | int | str] = field(default_factory=dict)
