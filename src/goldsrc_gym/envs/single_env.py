"""
Rank 4 — Single-instance `GoldSrcGymEnv` bridging either a built-in clean-room
procedural chamber OR an external `goldsrc_reborn --qa-shm` shared-memory slot,
with integrated upstream Taint-Gating and Layer-1/2 Bug Watchdogs.
"""

from __future__ import annotations

from typing import Any
import numpy as np

from goldsrc_gym.oracle.taint import TaintTracker
from goldsrc_gym.oracle.watchdogs import BugWatchdogSuite
from goldsrc_gym.procedural_gyms.simulator import ProceduralChamberSimulator
from goldsrc_gym.procedural_gyms.specs import FaultInjectionConfig
from goldsrc_gym.protocol.shm_layout import SharedMemorySlotBuffer
from goldsrc_gym.types import ActionCmd, ButtonMask, Observation


class GoldSrcGymEnv:
    """Gymnasium-style environment wrapping `QaShmSlot` + `TaintTracker` + `BugWatchdogSuite`."""

    def __init__(
        self,
        gym_id: str = "crouch_jump",
        *,
        seed: int = 1337,
        render_rgb: bool = False,
        enable_layer2_watchdogs: bool = True,
        faults: FaultInjectionConfig | None = None,
        external_shm: SharedMemorySlotBuffer | None = None,
    ) -> None:
        self.gym_id = gym_id
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self.shm = external_shm or SharedMemorySlotBuffer()
        self.simulator: ProceduralChamberSimulator | None = (
            None
            if external_shm is not None
            else ProceduralChamberSimulator(
                gym_id=gym_id,
                seed=self._seed,
                render_rgb=render_rgb,
                faults=faults,
                shm_buffer=self.shm,
            )
        )
        self.taint_tracker = TaintTracker()
        self.watchdogs = BugWatchdogSuite(enable_layer2=enable_layer2_watchdogs)
        self._visited_cells: set[int] = set()

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if seed is not None:
            self._seed = int(seed)
            self._rng = np.random.default_rng(self._seed)
        if self.simulator is not None:
            self.simulator.reset(seed=self._seed)
        obs = self.shm.read_observation()
        tel = self.shm.read_oracle_telemetry()
        self.taint_tracker.on_cold_reset(tel.map_stem)
        self.watchdogs.reset()
        self._visited_cells = {tel.spatial_cell_hash}
        return obs, {
            "map_stem": tel.map_stem,
            "tainted": False,
            "newly_tainted": False,
            "taint_flags": 0,
            "cell_key": tel.spatial_cell_hash,
            "findings": [],
        }

    def sample_random_action(self) -> ActionCmd:
        btn_choices = [
            0,
            int(ButtonMask.FORWARD),
            int(ButtonMask.JUMP),
            int(ButtonMask.DUCK),
            int(ButtonMask.JUMP | ButtonMask.DUCK),
            int(ButtonMask.USE),
            int(ButtonMask.ATTACK1),
        ]
        return ActionCmd(
            forward_move=float(self._rng.uniform(-0.2, 1.0)),
            side_move=float(self._rng.uniform(-0.5, 0.5)),
            delta_yaw_deg=float(self._rng.uniform(-10.0, 10.0)),
            button_mask=int(self._rng.choice(btn_choices)),
        )

    def save_snapshot(self) -> tuple[bytes, int]:
        blob = self.simulator.save_snapshot_bytes() if self.simulator is not None else b""
        return blob, self.taint_tracker.active_taint

    def restore_snapshot(self, blob: bytes, snapshot_taint: int = 0) -> Observation:
        restored_taint = int(snapshot_taint)
        if self.simulator is not None and blob:
            restored_taint |= self.simulator.restore_snapshot_bytes(blob)
        tel = self.shm.read_oracle_telemetry()
        self.taint_tracker.on_restore_snapshot(restored_taint, tel.map_stem)
        return self.shm.read_observation()

    def trigger_changelevel(self, next_gym_id: str) -> Observation:
        if self.simulator is not None:
            self.simulator.trigger_changelevel(next_gym_id)
        self.taint_tracker.on_changelevel(next_gym_id)
        return self.shm.read_observation()

    def step(self, action: ActionCmd) -> tuple[Observation, float, bool, dict[str, Any]]:
        cmd = action.clamped()
        if self.simulator is not None:
            ext_reward, done, milestone = self.simulator.step(cmd)
        else:
            self.shm.write_action(cmd)
            ext_reward = float(self.shm.slot.step_extrinsic_reward)
            done = bool(self.shm.slot.slot_flags & 4)
            milestone = bool(self.shm.slot.slot_flags & 8)

        obs = self.shm.read_observation()
        tel = self.shm.read_oracle_telemetry()
        is_tainted, newly_tainted, active_mask = self.taint_tracker.update(tel)
        findings = self.watchdogs.evaluate(obs, tel, cmd, active_mask)

        is_novel_cell = tel.spatial_cell_hash not in self._visited_cells
        if not is_tainted:
            self._visited_cells.add(tel.spatial_cell_hash)
        novelty = 1.0 if (is_novel_cell and not is_tainted) else 0.0

        snap_bytes = b""
        # A finished state is no restart point: restoring it would pay the goal reward again.
        if milestone and not done and not is_tainted and self.simulator is not None:
            snap_bytes = self.simulator.save_snapshot_bytes()

        info: dict[str, Any] = {
            "map_stem": tel.map_stem,
            "episode_seed": self._seed,
            "sim_tick": tel.total_sim_ticks,
            "cell_key": tel.spatial_cell_hash,
            "novelty": novelty,
            "phi_prev": 0.0,
            "phi_next": 0.0,
            "milestone_reached": milestone,
            "tainted": is_tainted,
            "newly_tainted": newly_tainted,
            "taint_flags": active_mask,
            "findings": findings,
            "snapshot": snap_bytes,
        }
        return obs, ext_reward, done, info

    def close(self) -> None:
        self.shm.close()
