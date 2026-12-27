"""
Rank 1 — Exact `ctypes` binding for `protocol/qa_shm_abi.h` (`GsrQaShmSlot`)
and zero-copy `mmap` / shared-memory ring buffer view.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import mmap
import numpy as np

from goldsrc_gym.types import (
    ActionCmd,
    ButtonMask,
    Observation,
    OracleTelemetry,
    RAY_H,
    RAY_W,
    RGB_C,
    RGB_H,
    RGB_W,
    SlotFlags,
)

GSR_QA_SHM_MAGIC = 0x4753514153484D31
GSR_QA_SHM_ABI_VERSION = 2
EXPECTED_SLOT_SIZE = 67136

REQUEST_RESET = 1  # values of `reset_requested`
REQUEST_PLACE = 2
EXPECTED_BLOCK_OFFSETS: dict[str, int] = {
    "magic": 0,
    "step_ticks": 48,
    "origin_g": 96,
    "taint_flags": 224,
    "ray_depth_q16": 320,
    "ray_mat_entity": 4928,
    "ray_luminance_q8": 7232,
    "rgb_160x120": 9536,
}


class QaShmSlot(ctypes.LittleEndianStructure):
    """67,136-byte cache-line aligned shared-memory slot matching `GsrQaShmSlot` in C11/C++20."""

    _fields_ = [
        # 1. Header & Lockstep Sequence Handshake [0 .. 47]
        ("magic", ctypes.c_uint64),
        ("abi_version", ctypes.c_uint32),
        ("slot_flags", ctypes.c_uint32),
        ("req_seq", ctypes.c_uint64),
        ("ack_seq", ctypes.c_uint64),
        ("episode_seed", ctypes.c_uint64),
        ("total_sim_ticks", ctypes.c_uint64),
        # 2. Action Command Input [48 .. 95]
        ("step_ticks", ctypes.c_uint32),
        ("fixed_dt", ctypes.c_float),
        ("forward_move", ctypes.c_float),
        ("side_move", ctypes.c_float),
        ("up_move", ctypes.c_float),
        ("delta_yaw_deg", ctypes.c_float),
        ("delta_pitch_deg", ctypes.c_float),
        ("button_mask", ctypes.c_uint32),
        ("weapon_select", ctypes.c_uint8),
        ("reset_requested", ctypes.c_uint8),
        ("strict_scripts", ctypes.c_uint8),
        ("skip_view", ctypes.c_uint8),
        ("reserved_act", ctypes.c_uint32 * 3),
        # 3. Fair Policy Proprioception & Audio Tokens [96 .. 223]
        ("origin_g", ctypes.c_float * 3),
        ("velocity_g", ctypes.c_float * 3),
        ("view_angles_deg", ctypes.c_float * 2),
        ("health", ctypes.c_int32),
        ("armor", ctypes.c_int32),
        ("active_clip", ctypes.c_int32),
        ("active_reserve", ctypes.c_int32),
        ("active_weapon_id", ctypes.c_uint32),
        ("owned_weapons_mask", ctypes.c_uint32),
        ("locomotion_flags", ctypes.c_uint32),
        ("step_extrinsic_reward", ctypes.c_float),
        ("damage_dir_rad", ctypes.c_float),
        ("damage_amount", ctypes.c_float),
        ("sound_tokens", ctypes.c_uint32 * 4),
        ("map_stem", ctypes.c_char * 32),
        ("spatial_cell_hash", ctypes.c_uint64),
        # 4. Oracle-Only Taint & Watchdog Telemetry [224 .. 319]
        ("taint_flags", ctypes.c_uint32),
        ("level_transition_count", ctypes.c_uint32),
        ("npc_script_stuck_tp_count", ctypes.c_uint32),
        ("npc_script_timeout_count", ctypes.c_uint32),
        ("all_solid_ticks", ctypes.c_uint32),
        ("nan_or_inf_events", ctypes.c_uint32),
        ("use_attempt_no_effect_streak", ctypes.c_uint32),
        ("platform_drift_speed_ups", ctypes.c_float),
        ("max_non_lamp_emissive_hdr", ctypes.c_float),
        ("hud_scope_quads_drawn", ctypes.c_uint32),
        ("active_dropped_weapon_models", ctypes.c_uint32),
        ("unexpected_vanished_weapons", ctypes.c_uint32),
        ("premature_culled_corpses", ctypes.c_uint32),
        ("map_crc32", ctypes.c_uint32),
        ("interaction_count", ctypes.c_uint32),
        ("items_taken_count", ctypes.c_uint32),
        ("platform_jump_loss_ups", ctypes.c_float),
        ("stuck_crate_count", ctypes.c_uint32),
        ("broken_but_there_count", ctypes.c_uint32),
        ("broke_wrongly_count", ctypes.c_uint32),
        ("did_not_break_count", ctypes.c_uint32),
        ("dead_button_count", ctypes.c_uint32),
        ("stopped_mover_count", ctypes.c_uint32),
        ("left_button_count", ctypes.c_uint32),
        # 5. Cache-Aligned Sensory Tensors [320 .. 67135]
        ("ray_depth_q16", (ctypes.c_uint16 * RAY_W) * RAY_H),
        ("ray_mat_entity", (ctypes.c_uint8 * RAY_W) * RAY_H),
        ("ray_luminance_q8", (ctypes.c_uint8 * RAY_W) * RAY_H),
        ("rgb_160x120", ((ctypes.c_uint8 * RGB_C) * RGB_W) * RGB_H),
    ]


class SharedMemorySlotBuffer:
    """Zero-copy anonymous or file-backed mmap wrapper around `QaShmSlot`."""

    def __init__(self, buf: mmap.mmap | bytearray | None = None) -> None:
        if buf is None:
            self._buf: mmap.mmap | bytearray = mmap.mmap(-1, EXPECTED_SLOT_SIZE)
            self._owns_mmap = True
        else:
            if len(buf) < EXPECTED_SLOT_SIZE:
                raise ValueError(f"Buffer size {len(buf)} < EXPECTED_SLOT_SIZE ({EXPECTED_SLOT_SIZE})")
            self._buf = buf
            self._owns_mmap = False

        self.slot = QaShmSlot.from_buffer(self._buf)
        if self.slot.magic == 0:
            self.slot.magic = GSR_QA_SHM_MAGIC
            self.slot.abi_version = GSR_QA_SHM_ABI_VERSION
            self.slot.slot_flags = int(SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY)
            self.slot.hud_scope_quads_drawn = 1

    def write_action(self, cmd: ActionCmd, *, strict_scripts: bool = True) -> int:
        c = cmd.clamped()
        self.slot.step_ticks = c.step_ticks
        self.slot.fixed_dt = c.fixed_dt
        self.slot.forward_move = c.forward_move
        self.slot.side_move = c.side_move
        self.slot.up_move = c.up_move
        self.slot.delta_yaw_deg = c.delta_yaw_deg
        self.slot.delta_pitch_deg = c.delta_pitch_deg
        self.slot.button_mask = c.button_mask
        self.slot.weapon_select = c.weapon_select
        self.slot.strict_scripts = 1 if strict_scripts else 0
        self.slot.req_seq = int(self.slot.ack_seq) + 1
        return int(self.slot.req_seq)

    def write_place(
        self, origin: Sequence[float], velocity: Sequence[float], yaw_deg: float, pitch_deg: float, *, ducking: bool = False
    ) -> int:
        """Ask the engine to put the player there. Clear `reset_requested` when it has answered."""
        for k in range(3):
            self.slot.origin_g[k] = float(origin[k])
            self.slot.velocity_g[k] = float(velocity[k])
        self.slot.view_angles_deg[0] = float(yaw_deg)
        self.slot.view_angles_deg[1] = float(pitch_deg)
        self.slot.button_mask = int(ButtonMask.DUCK) if ducking else 0
        self.slot.reset_requested = REQUEST_PLACE
        self.slot.req_seq = int(self.slot.ack_seq) + 1
        return int(self.slot.req_seq)

    def read_observation(self, *, copy_arrays: bool = True) -> Observation:
        depth = np.ctypeslib.as_array(self.slot.ray_depth_q16)
        mat_ent = np.ctypeslib.as_array(self.slot.ray_mat_entity)
        lum = np.ctypeslib.as_array(self.slot.ray_luminance_q8)
        has_rgb = bool(self.slot.slot_flags & int(SlotFlags.HAS_RGB))
        rgb = np.ctypeslib.as_array(self.slot.rgb_160x120) if has_rgb else None

        if copy_arrays:
            depth = depth.copy()
            mat_ent = mat_ent.copy()
            lum = lum.copy()
            if rgb is not None:
                rgb = rgb.copy()

        return Observation(
            origin_g=np.array(self.slot.origin_g[:], dtype=np.float32),
            velocity_g=np.array(self.slot.velocity_g[:], dtype=np.float32),
            view_angles_deg=np.array(self.slot.view_angles_deg[:], dtype=np.float32),
            health=int(self.slot.health),
            armor=int(self.slot.armor),
            active_clip=int(self.slot.active_clip),
            active_reserve=int(self.slot.active_reserve),
            active_weapon_id=int(self.slot.active_weapon_id),
            owned_weapons_mask=int(self.slot.owned_weapons_mask),
            locomotion_flags=int(self.slot.locomotion_flags),
            damage_dir_rad=float(self.slot.damage_dir_rad),
            damage_amount=float(self.slot.damage_amount),
            sound_tokens=np.array(self.slot.sound_tokens[:], dtype=np.uint32),
            ray_depth_q16=depth,
            ray_mat_entity=mat_ent,
            ray_luminance_q8=lum,
            rgb_160x120=rgb,
        )

    def read_oracle_telemetry(self) -> OracleTelemetry:
        raw_map = bytes(self.slot.map_stem).split(b"\x00", 1)[0].decode("ascii", errors="replace")
        return OracleTelemetry(
            map_stem=raw_map or "unknown",
            map_crc32=int(self.slot.map_crc32),
            total_sim_ticks=int(self.slot.total_sim_ticks),
            spatial_cell_hash=int(self.slot.spatial_cell_hash),
            taint_flags=int(self.slot.taint_flags),
            level_transition_count=int(self.slot.level_transition_count),
            npc_script_stuck_tp_count=int(self.slot.npc_script_stuck_tp_count),
            npc_script_timeout_count=int(self.slot.npc_script_timeout_count),
            all_solid_ticks=int(self.slot.all_solid_ticks),
            nan_or_inf_events=int(self.slot.nan_or_inf_events),
            use_attempt_no_effect_streak=int(self.slot.use_attempt_no_effect_streak),
            platform_drift_speed_ups=float(self.slot.platform_drift_speed_ups),
            max_non_lamp_emissive_hdr=float(self.slot.max_non_lamp_emissive_hdr),
            hud_scope_quads_drawn=int(self.slot.hud_scope_quads_drawn),
            active_dropped_weapon_models=int(self.slot.active_dropped_weapon_models),
            unexpected_vanished_weapons=int(self.slot.unexpected_vanished_weapons),
            premature_culled_corpses=int(self.slot.premature_culled_corpses),
            interaction_count=int(self.slot.interaction_count),
            items_taken_count=int(self.slot.items_taken_count),
            platform_jump_loss_ups=float(self.slot.platform_jump_loss_ups),
            stuck_crate_count=int(self.slot.stuck_crate_count),
            broken_but_there_count=int(self.slot.broken_but_there_count),
            broke_wrongly_count=int(self.slot.broke_wrongly_count),
            did_not_break_count=int(self.slot.did_not_break_count),
            dead_button_count=int(self.slot.dead_button_count),
            stopped_mover_count=int(self.slot.stopped_mover_count),
            left_button_count=int(self.slot.left_button_count),
        )

    def close(self) -> None:
        if self._owns_mmap and isinstance(self._buf, mmap.mmap):
            del self.slot
            self._buf.close()
            self._owns_mmap = False
