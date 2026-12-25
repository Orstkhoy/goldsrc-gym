"""
Rank 2 — Deterministic `100 Hz` clean-room chamber simulator writing directly into
`SharedMemorySlotBuffer` (`QaShmSlot`), enabling zero-asset training, ABI smoke tests,
and bit-exact savestate branching out of the box.
"""

from __future__ import annotations

import json
import math
import zlib
import numpy as np

from goldsrc_gym.procedural_gyms.specs import (
    FaultInjectionConfig,
    ProceduralGymSpec,
    get_procedural_gym_spec,
)
from goldsrc_gym.protocol.shm_layout import SharedMemorySlotBuffer
from goldsrc_gym.types import (
    ActionCmd,
    ButtonMask,
    LocomotionFlags,
    RAY_H,
    RAY_W,
    RGB_H,
    RGB_W,
    SlotFlags,
    TaintFlags,
)


class ProceduralChamberSimulator:
    """Clean-room deterministic GoldSrc-scale (`100 Hz`) skill chamber simulator."""

    def __init__(
        self,
        gym_id: str = "crouch_jump",
        *,
        seed: int = 1337,
        render_rgb: bool = False,
        faults: FaultInjectionConfig | None = None,
        shm_buffer: SharedMemorySlotBuffer | None = None,
    ) -> None:
        self.spec: ProceduralGymSpec = get_procedural_gym_spec(gym_id)
        self.render_rgb = bool(render_rgb)
        self.faults = faults or FaultInjectionConfig()
        self.shm = shm_buffer or SharedMemorySlotBuffer()

        self._rng = np.random.default_rng(seed)
        self._seed = int(seed)
        self._map_crc32 = zlib.crc32(self.spec.gym_id.encode("utf-8")) & 0xFFFFFFFF

        # Dynamic chamber state (100% serializable for Go-Explore savestates!)
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.health = 100
        self.armor = 25
        self.clip = 17
        self.reserve = 68
        self.total_ticks = 0
        self.step_count = 0
        self.obstacle_x = 150.0
        self.mechanism_unlocked = False
        self.crate_progress = 0.0
        self.grate_hp = 30.0
        self.ally_following = False
        self.ally_x = 90.0
        self.enemy_hp = 40.0
        self.dropped_guns = 0
        self.vanished_guns = 0
        self.taint_flags = 0
        self.level_transitions = 0
        self.npc_tp_count = 0
        self.npc_timeout_count = 0
        self.all_solid_ticks = 0
        self.use_no_effect_streak = 0
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = int(seed)
            self._rng = np.random.default_rng(self._seed)

        jitter = float(self._rng.uniform(-12.0, 12.0))
        self.pos[:] = (0.0, 0.0, 0.0)
        self.vel[:] = (0.0, 0.0, 0.0)
        self.yaw_deg = 0.0
        self.pitch_deg = 0.0
        self.health = 100
        self.armor = 25
        self.clip = 17
        self.reserve = 68
        self.total_ticks = 0
        self.step_count = 0
        self.obstacle_x = 150.0 + jitter
        self.mechanism_unlocked = not (
            self.spec.requires_crate_push
            or self.spec.requires_button_press
            or self.spec.requires_breakable_attack
            or self.spec.requires_ally_escort
            or self.spec.requires_combat_clear
        )
        self.crate_progress = 0.0
        self.grate_hp = 30.0
        self.ally_following = False
        self.ally_x = 72.0
        self.enemy_hp = 40.0
        self.dropped_guns = 0
        self.vanished_guns = 0
        self.taint_flags = 0
        self.level_transitions = 0
        self.npc_tp_count = 0
        self.npc_timeout_count = 0
        self.all_solid_ticks = 0
        self.use_no_effect_streak = 0
        self._sync_to_shm(extrinsic_reward=0.0, done=False, milestone=False, is_scoped=False, drift_ups=0.0)

    def save_snapshot_bytes(self) -> bytes:
        state = {
            "gym_id": self.spec.gym_id,
            "seed": self._seed,
            "pos": self.pos.tolist(),
            "vel": self.vel.tolist(),
            "yaw_deg": self.yaw_deg,
            "pitch_deg": self.pitch_deg,
            "health": self.health,
            "armor": self.armor,
            "clip": self.clip,
            "reserve": self.reserve,
            "total_ticks": self.total_ticks,
            "step_count": self.step_count,
            "obstacle_x": self.obstacle_x,
            "mechanism_unlocked": self.mechanism_unlocked,
            "crate_progress": self.crate_progress,
            "grate_hp": self.grate_hp,
            "ally_following": self.ally_following,
            "ally_x": self.ally_x,
            "enemy_hp": self.enemy_hp,
            "dropped_guns": self.dropped_guns,
            "vanished_guns": self.vanished_guns,
            "taint_flags": self.taint_flags,
            "level_transitions": self.level_transitions,
            "npc_tp_count": self.npc_tp_count,
            "npc_timeout_count": self.npc_timeout_count,
            "all_solid_ticks": self.all_solid_ticks,
            "use_no_effect_streak": self.use_no_effect_streak,
        }
        return json.dumps(state, separators=(",", ":")).encode("utf-8")

    def restore_snapshot_bytes(self, blob: bytes) -> int:
        st = json.loads(blob.decode("utf-8"))
        if st["gym_id"] != self.spec.gym_id:
            self.spec = get_procedural_gym_spec(st["gym_id"])
            self._map_crc32 = zlib.crc32(self.spec.gym_id.encode("utf-8")) & 0xFFFFFFFF
        self._seed = int(st["seed"])
        self.pos[:] = st["pos"]
        self.vel[:] = st["vel"]
        self.yaw_deg = float(st["yaw_deg"])
        self.pitch_deg = float(st["pitch_deg"])
        self.health = int(st["health"])
        self.armor = int(st["armor"])
        self.clip = int(st["clip"])
        self.reserve = int(st["reserve"])
        self.total_ticks = int(st["total_ticks"])
        self.step_count = int(st["step_count"])
        self.obstacle_x = float(st["obstacle_x"])
        self.mechanism_unlocked = bool(st["mechanism_unlocked"])
        self.crate_progress = float(st["crate_progress"])
        self.grate_hp = float(st["grate_hp"])
        self.ally_following = bool(st["ally_following"])
        self.ally_x = float(st["ally_x"])
        self.enemy_hp = float(st["enemy_hp"])
        self.dropped_guns = int(st["dropped_guns"])
        self.vanished_guns = int(st["vanished_guns"])
        self.taint_flags = int(st["taint_flags"])
        self.level_transitions = int(st["level_transitions"])
        self.npc_tp_count = int(st["npc_tp_count"])
        self.npc_timeout_count = int(st["npc_timeout_count"])
        self.all_solid_ticks = int(st["all_solid_ticks"])
        self.use_no_effect_streak = int(st["use_no_effect_streak"])
        self._sync_to_shm(extrinsic_reward=0.0, done=False, milestone=False, is_scoped=False, drift_ups=0.0)
        return self.taint_flags

    def trigger_changelevel(self, next_gym_id: str) -> None:
        """Transition to a new map while strictly preserving monotonic taint & vitals!"""
        self.spec = get_procedural_gym_spec(next_gym_id)
        self._map_crc32 = zlib.crc32(self.spec.gym_id.encode("utf-8")) & 0xFFFFFFFF
        self.pos[:] = (0.0, 0.0, 0.0)
        self.vel[:] = (0.0, 0.0, 0.0)
        self.step_count = 0
        self.level_transitions += 1
        self._sync_to_shm(extrinsic_reward=0.0, done=False, milestone=True, is_scoped=False, drift_ups=0.0)

    def step(self, cmd: ActionCmd) -> tuple[float, bool, bool]:
        c = cmd.clamped()
        self.shm.write_action(c)
        prev_x = float(self.pos[0])
        prev_unlocked = self.mechanism_unlocked
        self.step_count += 1

        btns = int(c.button_mask)
        ducking = bool(btns & int(ButtonMask.DUCK))
        jumping = bool(btns & int(ButtonMask.JUMP))
        using = bool(btns & int(ButtonMask.USE))
        attacking = bool(btns & int(ButtonMask.ATTACK1))
        is_scoped = bool(btns & int(ButtonMask.ATTACK2))

        self.yaw_deg = (self.yaw_deg + c.delta_yaw_deg) % 360.0
        self.pitch_deg = float(np.clip(self.pitch_deg + c.delta_pitch_deg, -89.0, 89.0))
        yaw_rad = math.radians(self.yaw_deg)
        fwd_x, fwd_y = math.cos(yaw_rad), math.sin(yaw_rad)
        right_x, right_y = math.sin(yaw_rad), -math.cos(yaw_rad)

        speed_cap = 110.0 if ducking else 260.0
        drift_ups = 0.0

        for _ in range(c.step_ticks):
            dt = c.fixed_dt
            self.total_ticks += 1

            wish_x = (fwd_x * c.forward_move + right_x * c.side_move) * speed_cap
            wish_y = (fwd_y * c.forward_move + right_y * c.side_move) * speed_cap
            self.vel[0] = wish_x
            self.vel[1] = wish_y

            if self.pos[2] <= 0.01 and jumping:
                self.vel[2] = 268.0
            elif self.spec.requires_ladder_climb and abs(self.pos[0] - self.obstacle_x) <= 28.0 and c.forward_move > 0.1:
                self.vel[2] = 180.0
            else:
                self.vel[2] -= 800.0 * dt

            next_x = float(self.pos[0] + self.vel[0] * dt)
            next_y = float(np.clip(self.pos[1] + self.vel[1] * dt, -96.0, 96.0))
            next_z = max(0.0, float(self.pos[2] + self.vel[2] * dt))
            if next_z == 0.0 and self.vel[2] < 0.0:
                self.vel[2] = 0.0

            # Chamber-specific mechanics & synthetic QA fault hooks
            next_x, drift_ups = self._apply_chamber_rules(
                next_x=next_x,
                next_z=next_z,
                dt=dt,
                ducking=ducking,
                using=using,
                attacking=attacking,
                move_mag=abs(c.forward_move) + abs(c.side_move),
            )
            self.pos[:] = (next_x, next_y, next_z)

        if self.faults.inject_hull_all_solid:
            self.all_solid_ticks += c.step_ticks
            self.taint_flags |= int(TaintFlags.HULL_ALL_SOLID)

        milestone = (not prev_unlocked and self.mechanism_unlocked) or (self.pos[0] >= self.spec.goal_x_g)
        goal_hit = bool(self.pos[0] >= self.spec.goal_x_g)
        timed_out = self.step_count >= self.spec.max_episode_steps
        done = goal_hit or timed_out or self.health <= 0

        progress_r = max(0.0, float(self.pos[0]) - prev_x) * 0.01
        unlock_r = 1.0 if (not prev_unlocked and self.mechanism_unlocked) else 0.0
        goal_r = 5.0 if goal_hit else 0.0
        extrinsic = float(progress_r + unlock_r + goal_r)

        self._sync_to_shm(
            extrinsic_reward=extrinsic,
            done=done,
            milestone=milestone,
            is_scoped=is_scoped,
            drift_ups=drift_ups,
        )
        return extrinsic, done, milestone

    def _apply_chamber_rules(
        self,
        *,
        next_x: float,
        next_z: float,
        dt: float,
        ducking: bool,
        using: bool,
        attacking: bool,
        move_mag: float,
    ) -> tuple[float, float]:
        drift_ups = 0.0
        near_obs = abs(self.pos[0] - self.obstacle_x) <= 44.0

        if self.spec.requires_crouch_jump and next_x > self.obstacle_x and self.pos[0] <= self.obstacle_x:
            if not (ducking and next_z >= 24.0):
                next_x = self.obstacle_x

        if self.spec.requires_crate_push and not self.mechanism_unlocked:
            if near_obs and (using or move_mag > 0.2):
                self.crate_progress += 70.0 * dt
                if self.crate_progress >= 64.0:
                    self.mechanism_unlocked = True
            if not self.mechanism_unlocked and next_x > self.obstacle_x:
                next_x = self.obstacle_x

        if self.spec.requires_button_press and not self.mechanism_unlocked:
            if near_obs and using:
                if self.faults.inject_dead_button:
                    self.use_no_effect_streak += 1
                else:
                    self.mechanism_unlocked = True
                    self.use_no_effect_streak = 0
            if not self.mechanism_unlocked and next_x > self.obstacle_x + 32.0:
                next_x = self.obstacle_x + 32.0

        if self.spec.requires_ladder_climb and next_x > self.obstacle_x and next_z < 160.0:
            next_x = self.obstacle_x

        if self.spec.requires_tram_ride and self.pos[0] >= self.obstacle_x - 20.0:
            tram_vx = 140.0
            next_x += tram_vx * dt
            if self.faults.inject_platform_slip and move_mag < 1e-3:
                drift_ups = 60.0  # slower than any real tram
                next_x -= drift_ups * dt

        if self.spec.requires_breakable_attack and not self.mechanism_unlocked:
            if near_obs and attacking:
                self.grate_hp -= 18.0
                if self.grate_hp <= 0.0:
                    self.mechanism_unlocked = True
            if not self.mechanism_unlocked and next_x > self.obstacle_x:
                next_x = self.obstacle_x

        if self.spec.requires_ally_escort and not self.mechanism_unlocked:
            if using and abs(self.pos[0] - self.ally_x) <= 64.0:
                self.ally_following = True
            if self.ally_following:
                if self.faults.inject_npc_stuck_teleport:
                    self.ally_x = self.obstacle_x
                    self.npc_tp_count += 1
                    self.taint_flags |= int(TaintFlags.NPC_SCRIPT_STUCK_TELEPORT)
                    self.mechanism_unlocked = True
                elif self.faults.inject_npc_script_timeout:
                    self.npc_timeout_count += 1
                    self.taint_flags |= int(TaintFlags.NPC_SCRIPT_TIMEOUT)
                    self.mechanism_unlocked = True
                else:
                    self.ally_x = min(self.obstacle_x, self.ally_x + 150.0 * dt)
                    if self.ally_x >= self.obstacle_x - 8.0:
                        self.mechanism_unlocked = True
            if not self.mechanism_unlocked and next_x > self.obstacle_x + 16.0:
                next_x = self.obstacle_x + 16.0

        if self.spec.requires_combat_clear and not self.mechanism_unlocked:
            if attacking and self.clip > 0:
                self.clip -= 1
                self.enemy_hp -= 20.0
                if self.enemy_hp <= 0.0:
                    self.mechanism_unlocked = True
                    self.dropped_guns = 1
            if not self.mechanism_unlocked and next_x > self.obstacle_x:
                next_x = self.obstacle_x

        if self.faults.inject_vanished_dropped_gun and self.dropped_guns > 0:
            self.dropped_guns = 0
            self.vanished_guns += 1

        return next_x, drift_ups

    def _visible_obstacle(self) -> tuple[slice, slice] | None:
        """Ray grid rows and columns that the obstacle covers, or `None` once it is open or behind."""
        if not self.mechanism_unlocked:
            return slice(10, 28), slice(20, 44)  # closed door, grate, crate gap or enemy
        if self.pos[0] > self.obstacle_x:
            return None
        if self.spec.requires_crouch_jump:
            return slice(18, 34), slice(20, 44)  # ledge below the vent opening
        if self.spec.requires_ladder_climb:
            return slice(2, 34), slice(28, 36)  # tall narrow ladder
        if self.spec.requires_tram_ride:
            return slice(26, 34), slice(12, 52)  # low wide platform edge
        return None

    def _sync_to_shm(
        self,
        *,
        extrinsic_reward: float,
        done: bool,
        milestone: bool,
        is_scoped: bool,
        drift_ups: float,
    ) -> None:
        s = self.shm.slot
        flags = SlotFlags.HAS_RAYGRID | SlotFlags.WORKER_READY
        if self.render_rgb:
            flags |= SlotFlags.HAS_RGB
        if done:
            flags |= SlotFlags.EPISODE_DONE
        if milestone:
            flags |= SlotFlags.MILESTONE_REACHED
        s.slot_flags = int(flags)
        s.episode_seed = self._seed
        s.total_sim_ticks = self.total_ticks

        s.origin_g[0], s.origin_g[1], s.origin_g[2] = float(self.pos[0]), float(self.pos[1]), float(self.pos[2])
        s.velocity_g[0], s.velocity_g[1], s.velocity_g[2] = float(self.vel[0]), float(self.vel[1]), float(self.vel[2])
        s.view_angles_deg[0], s.view_angles_deg[1] = float(self.yaw_deg), float(self.pitch_deg)
        s.health = self.health
        s.armor = self.armor
        s.active_clip = self.clip
        s.active_reserve = self.reserve
        s.active_weapon_id = 2
        s.owned_weapons_mask = 0b111

        loco = LocomotionFlags.HAS_SUIT
        if self.pos[2] <= 0.01:
            loco |= LocomotionFlags.ON_GROUND
        if int(s.button_mask) & int(ButtonMask.DUCK):
            loco |= LocomotionFlags.DUCKING
        if self.spec.requires_ladder_climb and abs(self.pos[0] - self.obstacle_x) <= 28.0:
            loco |= LocomotionFlags.ON_LADDER
        if self.spec.requires_tram_ride and self.pos[0] >= self.obstacle_x - 20.0:
            loco |= LocomotionFlags.ON_MOVING_PLATFORM
        if is_scoped:
            loco |= LocomotionFlags.IS_SCOPED
        s.locomotion_flags = int(loco)
        s.step_extrinsic_reward = float(extrinsic_reward)
        s.map_stem = self.spec.gym_id.encode("ascii")[:31]

        cell_x = int(self.pos[0] // 64.0) & 0xFFFF
        cell_z = int(self.pos[2] // 32.0) & 0xFF
        trig_bit = 1 if self.mechanism_unlocked else 0
        s.spatial_cell_hash = ((self._map_crc32 & 0xFFFFFFFF) << 32) | (trig_bit << 24) | (cell_z << 16) | cell_x

        # Oracle counters
        s.taint_flags = self.taint_flags
        s.level_transition_count = self.level_transitions
        s.npc_script_stuck_tp_count = self.npc_tp_count
        s.npc_script_timeout_count = self.npc_timeout_count
        s.all_solid_ticks = self.all_solid_ticks
        s.use_attempt_no_effect_streak = self.use_no_effect_streak
        s.platform_drift_speed_ups = float(drift_ups)
        s.max_non_lamp_emissive_hdr = 9.5 if self.faults.inject_emissive_crate_hdr else 0.35
        s.hud_scope_quads_drawn = 0 if (is_scoped and self.faults.inject_missing_scope_sprite) else (4 if is_scoped else 1)
        s.active_dropped_weapon_models = self.dropped_guns
        s.unexpected_vanished_weapons = self.vanished_guns
        s.map_crc32 = self._map_crc32

        # Populate deterministic 64x36 RayGrid & optional 160x120 RGB
        dist_to_goal = max(16.0, float(self.spec.goal_x_g - self.pos[0]))
        dist_to_obs = max(8.0, abs(float(self.obstacle_x - self.pos[0])))
        depth_arr = np.ctypeslib.as_array(s.ray_depth_q16)
        mat_arr = np.ctypeslib.as_array(s.ray_mat_entity)
        lum_arr = np.ctypeslib.as_array(s.ray_luminance_q8)

        base_q16 = int(np.clip((dist_to_goal / 1024.0) * 65535.0, 256, 65535))
        obs_q16 = int(np.clip((dist_to_obs / 1024.0) * 65535.0, 128, 65535))
        depth_arr[:, :] = base_q16
        mat_arr[:, :] = 0x10
        obstacle = self._visible_obstacle()
        if obstacle is not None:
            depth_arr[obstacle] = obs_q16
            mat_arr[obstacle] = 0x42
        lum_arr[:, :] = 250 if self.faults.inject_emissive_crate_hdr else 112

        if self.render_rgb:
            rgb_arr = np.ctypeslib.as_array(s.rgb_160x120)
            far_b = int(np.clip(255 - base_q16 // 256, 30, 240))
            rgb_arr[:60, :, :] = (72, 86, far_b)
            rgb_arr[60:, :, :] = (96, 102, far_b // 2)
            if obstacle is not None:
                rows, cols = obstacle
                near_r = int(np.clip(255 - obs_q16 // 128, 48, 245))
                rgb_arr[
                    rows.start * RGB_H // RAY_H : rows.stop * RGB_H // RAY_H,
                    cols.start * RGB_W // RAY_W : cols.stop * RGB_W // RAY_W,
                ] = (near_r, 85, 60)

        s.ack_seq = s.req_seq
