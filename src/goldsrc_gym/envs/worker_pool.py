"""
Rank 4 — Live `EngineWorkerPool` Subprocess Supervisor & Crash-Fuzzing Harness.

Launches and supervises `N` external `goldsrc_reborn` worker processes over
named POSIX/Win32 shared memory (`--qa-shm`) + localhost JSON-RPC (`--qa-rpc`)
with `shell=False`. If a worker crashes (`ASan`/`UBSan`/segfault) or deadlocks,
emits a `L1_ENGINE_WORKER_CRASH` `BugFinding` with the trailing `ActionCmd`
ring buffer and automatically respawns the worker so training continues!
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import os
import pathlib
import subprocess
import time
from typing import Any
import uuid
import numpy as np

from goldsrc_gym.oracle.taint import TaintTracker
from goldsrc_gym.oracle.watchdogs import BugWatchdogSuite
from goldsrc_gym.protocol.rpc_client import QaRpcClient
from goldsrc_gym.protocol.shm_named import NamedSharedMemorySlot
from goldsrc_gym.types import ActionCmd, BugFinding, ButtonMask, Observation, SlotFlags, TaintFlags


@dataclass(slots=True)
class EngineWorkerConfig:
    """Configuration for spawning external `goldsrc_reborn` QA/RL worker processes."""

    engine_binary: pathlib.Path | None = None
    custom_command: list[str] | None = None
    game_dir: pathlib.Path | None = None
    initial_map: str = "c0a0"
    rhi_backend: str = "null"
    headless: bool = True
    strict_scripts: bool = True
    enable_layer2_watchdogs: bool = True
    base_rpc_port: int = 27120
    startup_timeout_s: float = 5.0
    step_timeout_s: float = 2.0
    trailing_cmd_history: int = 64


class EngineWorkerHandle:
    """Single supervised engine worker process bound to one `NamedSharedMemorySlot`."""

    def __init__(self, worker_idx: int, config: EngineWorkerConfig, *, seed: int = 1337) -> None:
        self.worker_idx = int(worker_idx)
        self.config = config
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self.rpc_port = int(config.base_rpc_port) + self.worker_idx
        uid = uuid.uuid4().hex[:8]
        self.shm_name = f"gsr_qa_w{self.worker_idx}_{os.getpid()}_{uid}"[:44]
        self.shm = NamedSharedMemorySlot(self.shm_name, create=True)
        self.rpc: QaRpcClient | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self.taint_tracker = TaintTracker()
        self.watchdogs = BugWatchdogSuite(enable_layer2=config.enable_layer2_watchdogs)
        self.cmd_ring: deque[ActionCmd] = deque(maxlen=max(8, config.trailing_cmd_history))
        self.crash_count: int = 0
        self._visited_cells: set[int] = set()

    def _build_argv(self) -> list[str]:
        if self.config.custom_command is not None:
            argv = list(self.config.custom_command)
        elif self.config.engine_binary is not None:
            exe = pathlib.Path(self.config.engine_binary).expanduser().resolve()
            argv = [str(exe)]
        else:
            raise ValueError("Either engine_binary or custom_command must be set in EngineWorkerConfig")

        argv.extend(
            [
                f"--backend={self.config.rhi_backend}",
                f"--qa-shm={self.shm_name}",
                f"--qa-rpc=127.0.0.1:{self.rpc_port}",
                f"--map={self.config.initial_map}",
            ]
        )
        if self.config.headless:
            argv.append("--headless")
        if self.config.game_dir is not None:
            gdir = pathlib.Path(self.config.game_dir).expanduser().resolve()
            argv.append(f"--game={gdir}")
        return argv

    def start(self) -> None:
        self.stop(unlink_shm=False)
        self.shm.buffer.slot.req_seq = 0
        self.shm.buffer.slot.ack_seq = 0
        self.shm.buffer.slot.slot_flags = int(SlotFlags.HAS_RAYGRID)

        argv = self._build_argv()
        self.proc = subprocess.Popen(
            argv,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self.rpc = QaRpcClient(host="127.0.0.1", port=self.rpc_port, timeout_s=self.config.startup_timeout_s)

        deadline = time.perf_counter() + self.config.startup_timeout_s
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                out = self.proc.stdout.read().decode("utf-8", errors="replace") if self.proc.stdout else ""
                raise RuntimeError(f"Engine worker exited during startup (code {self.proc.returncode}): {out[:400]}")
            if self.shm.buffer.slot.slot_flags & int(SlotFlags.WORKER_READY):
                return
            time.sleep(0.01)
        raise TimeoutError(f"Engine worker {self.worker_idx} did not set WORKER_READY within {self.config.startup_timeout_s}s")

    def reset(self, *, seed: int | None = None, map_stem: str | None = None) -> tuple[Observation, dict[str, Any]]:
        if seed is not None:
            self._seed = int(seed)
            self._rng = np.random.default_rng(self._seed)
        if self.proc is None or self.proc.poll() is not None:
            self.start()

        target_map = map_stem or self.config.initial_map
        self.cmd_ring.clear()
        self.shm.buffer.slot.episode_seed = self._seed
        self.shm.buffer.slot.reset_requested = 1
        try:
            self.shm.step_lockstep(
                ActionCmd(step_ticks=1),
                strict_scripts=self.config.strict_scripts,
                timeout_s=self.config.step_timeout_s,
                proc=self.proc,
            )
        finally:
            self.shm.buffer.slot.reset_requested = 0

        obs = self.shm.buffer.read_observation()
        tel = self.shm.buffer.read_oracle_telemetry()
        self.taint_tracker.on_cold_reset(tel.map_stem or target_map)
        self.watchdogs.reset()
        self._visited_cells = {tel.spatial_cell_hash}
        return obs, {
            "map_stem": tel.map_stem or target_map,
            "tainted": False,
            "newly_tainted": False,
            "taint_flags": 0,
            "cell_key": tel.spatial_cell_hash,
            "findings": [],
            "trailing_trace": [],
        }

    def sample_random_action(self) -> ActionCmd:
        btns = [0, int(ButtonMask.FORWARD), int(ButtonMask.JUMP), int(ButtonMask.USE), int(ButtonMask.ATTACK1)]
        return ActionCmd(
            forward_move=float(self._rng.uniform(-0.2, 1.0)),
            side_move=float(self._rng.uniform(-0.5, 0.5)),
            delta_yaw_deg=float(self._rng.uniform(-10.0, 10.0)),
            button_mask=int(self._rng.choice(btns)),
        )

    def step(self, action: ActionCmd) -> tuple[Observation, float, bool, dict[str, Any]]:
        cmd = action.clamped()
        self.cmd_ring.append(cmd)
        if self.proc is None:
            self.start()

        try:
            assert self.proc is not None
            if self.proc.poll() is not None:
                raise RuntimeError(f"Worker process exited unexpectedly with code {self.proc.returncode}")
            self.shm.step_lockstep(
                cmd,
                strict_scripts=self.config.strict_scripts,
                timeout_s=self.config.step_timeout_s,
                proc=self.proc,
            )
            if self.proc.poll() is not None and self.proc.returncode != 0:
                raise RuntimeError(f"Worker process crashed after step with code {self.proc.returncode}")
        except (TimeoutError, RuntimeError) as exc:
            self.crash_count += 1
            last_obs = self.shm.buffer.read_observation()
            last_tel = self.shm.buffer.read_oracle_telemetry()
            exit_code = self.proc.poll() if self.proc is not None else -1
            crash_finding = BugFinding(
                rule_id="L1_ENGINE_WORKER_CRASH",
                layer=1,
                severity="critical",
                summary=f"Engine worker crash or lockstep hang ({exc})",
                map_stem=last_tel.map_stem,
                map_crc32=last_tel.map_crc32,
                sim_tick=last_tel.total_sim_ticks,
                origin_g=(float(last_obs.origin_g[0]), float(last_obs.origin_g[1]), float(last_obs.origin_g[2])),
                view_angles_deg=(float(last_obs.view_angles_deg[0]), float(last_obs.view_angles_deg[1])),
                taint_flags=int(TaintFlags.NAN_OR_INF_STATE),
                details={"exit_code": int(exit_code if exit_code is not None else -1), "crash_count": self.crash_count},
            )
            crash_trace = list(self.cmd_ring)
            # Respawn cleanly so vectorized training continues!
            self.start()
            obs, _ = self.reset()
            return obs, 0.0, True, {
                "map_stem": last_tel.map_stem,
                "sim_tick": last_tel.total_sim_ticks,
                "cell_key": last_tel.spatial_cell_hash,
                "novelty": 0.0,
                "phi_prev": 0.0,
                "phi_next": 0.0,
                "milestone_reached": False,
                "tainted": True,
                "newly_tainted": True,
                "taint_flags": int(TaintFlags.NAN_OR_INF_STATE),
                "findings": [crash_finding],
                "trailing_trace": crash_trace,
                "snapshot": b"",
            }

        obs = self.shm.buffer.read_observation()
        tel = self.shm.buffer.read_oracle_telemetry()
        ext_r = float(self.shm.buffer.slot.step_extrinsic_reward)
        done = bool(self.shm.buffer.slot.slot_flags & int(SlotFlags.EPISODE_DONE))
        milestone = bool(self.shm.buffer.slot.slot_flags & int(SlotFlags.MILESTONE_REACHED))

        is_tainted, newly_tainted, active_mask = self.taint_tracker.update(tel)
        findings = self.watchdogs.evaluate(obs, tel, cmd, active_mask)

        is_novel = tel.spatial_cell_hash not in self._visited_cells
        if not is_tainted:
            self._visited_cells.add(tel.spatial_cell_hash)

        return obs, ext_r, done, {
            "map_stem": tel.map_stem,
            "sim_tick": tel.total_sim_ticks,
            "cell_key": tel.spatial_cell_hash,
            "novelty": 1.0 if (is_novel and not is_tainted) else 0.0,
            "phi_prev": 0.0,
            "phi_next": 0.0,
            "milestone_reached": milestone,
            "tainted": is_tainted,
            "newly_tainted": newly_tainted,
            "taint_flags": active_mask,
            "findings": findings,
            "trailing_trace": list(self.cmd_ring) if findings else [],
            "snapshot": b"",
        }

    def stop(self, *, unlink_shm: bool = True) -> None:
        if self.rpc is not None:
            self.rpc.close()
            self.rpc = None
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=1.0)
            if self.proc.stdout is not None:
                self.proc.stdout.close()
            self.proc = None
        if unlink_shm:
            self.shm.close(unlink=True)


class EngineWorkerPool:
    """Vectorized supervisor managing `N` live `EngineWorkerHandle` processes."""

    def __init__(self, num_envs: int, config: EngineWorkerConfig, *, seed: int = 1337) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = int(num_envs)
        self.config = config
        self.workers = [
            EngineWorkerHandle(i, config, seed=seed + i * 7919) for i in range(self.num_envs)
        ]

    def reset(self, *, seed: int | None = None) -> list[Observation]:
        out: list[Observation] = []
        for idx, w in enumerate(self.workers):
            sub_seed = (seed + idx * 7919) if seed is not None else None
            obs, _ = w.reset(seed=sub_seed)
            out.append(obs)
        return out

    def sample_random_actions(self) -> list[ActionCmd]:
        return [w.sample_random_action() for w in self.workers]

    def step(
        self, actions: Sequence[ActionCmd]
    ) -> tuple[list[Observation], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}")

        next_obs: list[Observation] = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []

        for idx, (w, act) in enumerate(zip(self.workers, actions)):
            obs, rew, done, info = w.step(act)
            if done and not any(f.rule_id == "L1_ENGINE_WORKER_CRASH" for f in info["findings"]):
                info["terminal_observation"] = obs
                obs, _ = w.reset()
            next_obs.append(obs)
            rewards[idx] = rew
            dones[idx] = done
            infos.append(info)

        return next_obs, rewards, dones, infos

    def close(self) -> None:
        for w in self.workers:
            w.stop(unlink_shm=True)
