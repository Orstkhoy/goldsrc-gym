"""
Rank 4 — Live `EngineWorkerPool` Subprocess Supervisor & Crash-Fuzzing Harness.

Launches and supervises `N` external engine QA worker processes over named
POSIX/Win32 shared memory (`--qa-shm`) + localhost JSON-RPC (`--qa-rpc`) with
`shell=False`. All workers step at the same time. If one crashes
(`ASan`/`UBSan`/segfault) or deadlocks, the pool emits a `L1_ENGINE_WORKER_CRASH`
`BugFinding` with the trailing `ActionCmd` ring buffer and restarts it. A worker
that cannot be restarted is disabled, and the others carry on.

The worker program must keep running and answer `req_seq`. The normal
`goldsrc_reborn` game does not: without a window it runs one frame and exits.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import logging
import os
import pathlib
import subprocess
import threading
import time
from typing import Any
import uuid
import numpy as np

from goldsrc_gym.oracle.taint import TaintTracker
from goldsrc_gym.oracle.watchdogs import BugWatchdogSuite
from goldsrc_gym.protocol.rpc_client import QaRpcClient
from goldsrc_gym.protocol.shm_named import NamedSharedMemorySlot
from goldsrc_gym.types import ActionCmd, BugFinding, ButtonMask, Observation, SlotFlags, TaintFlags

_LOG = logging.getLogger(__name__)
_OUTPUT_TAIL_BYTES = 16 * 1024


def split_game_dir(game_dir: pathlib.Path) -> tuple[pathlib.Path, str]:
    """
    Split a local game folder into the engine's `(--base, --game)` pair.

    Accepts the mod folder (`.../Half-Life/valve`) or the installation folder that contains `valve/`.
    """
    resolved = pathlib.Path(game_dir).expanduser().resolve()
    if (resolved / "valve").is_dir():
        return resolved, "valve"
    return resolved.parent, resolved.name


class _OutputDrain:
    """Reads a worker's output in the background so a full pipe never blocks it. Keeps only the tail."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._tail = bytearray()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="gsr-worker-output", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while chunk := self._stream.read(65536):
                with self._lock:
                    self._tail += chunk
                    del self._tail[:-_OUTPUT_TAIL_BYTES]
        except (OSError, ValueError):
            pass

    def text(self) -> str:
        with self._lock:
            return bytes(self._tail).decode("utf-8", errors="replace")

    def finish(self, timeout_s: float = 1.0) -> str:
        """Wait for the output of an exited worker to be read completely, then return the tail."""
        self._thread.join(timeout_s)
        return self.text()

    def close(self) -> None:
        self._thread.join(1.0)
        # A child of the worker may still hold the pipe. Closing it during a read could block.
        if not self._thread.is_alive():
            self._stream.close()


@dataclass(slots=True)
class EngineWorkerConfig:
    """
    Configuration for spawning external QA/RL engine worker processes.

    `game_dir` is a mod folder such as `.../Half-Life/valve`, or the folder that contains `valve/`.
    Timeouts leave room for map loads, which take over a second and also happen inside a step
    when the player crosses a `trigger_changelevel`.
    """

    engine_binary: pathlib.Path | None = None
    custom_command: list[str] | None = None
    game_dir: pathlib.Path | None = None
    initial_map: str = "c0a0"
    rhi_backend: str = "null"
    strict_scripts: bool = True
    enable_layer2_watchdogs: bool = True
    base_rpc_port: int = 27120
    startup_timeout_s: float = 30.0
    step_timeout_s: float = 10.0
    max_restart_attempts: int = 3
    trailing_cmd_history: int = 64
    env: dict[str, str] = field(default_factory=dict)  # added to the environment of the workers


@dataclass(slots=True)
class ReplayOutcome:
    """How far a replay got. `crash` is set when the engine died or froze on the way."""

    arrived: bool = False
    steps: int = 0
    crash: BugFinding | None = None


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
        self.disabled_reason: str | None = None
        self._output: _OutputDrain | None = None
        self._visited_cells: set[int] = set()
        self._pending_cmd: ActionCmd | None = None
        self._pending_seq: int = 0
        self._pending_deadline: float = 0.0
        self._pending_error: Exception | None = None

    @property
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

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
                f"--parent-pid={os.getpid()}",
            ]
        )
        if self.config.game_dir is not None:
            base, mod = split_game_dir(self.config.game_dir)
            argv.extend([f"--base={base}", f"--game={mod}"])
        return argv

    def set_seed(self, seed: int) -> None:
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)

    def launch(self) -> None:
        """Start the process without waiting for it. Follow with `wait_ready()`."""
        self.stop(unlink_shm=False)
        self.shm.buffer.slot.req_seq = 0
        self.shm.buffer.slot.ack_seq = 0
        self.shm.buffer.slot.slot_flags = int(SlotFlags.HAS_RAYGRID)

        self.proc = subprocess.Popen(
            self._build_argv(),
            shell=False,
            bufsize=0,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env={**os.environ, **self.config.env} if self.config.env else None,
        )
        self._output = _OutputDrain(self.proc.stdout)
        self.rpc = QaRpcClient(host="127.0.0.1", port=self.rpc_port, timeout_s=self.config.startup_timeout_s)

    def wait_ready(self) -> None:
        assert self.proc is not None and self._output is not None
        deadline = time.perf_counter() + self.config.startup_timeout_s
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                out = self._output.finish()
                hint = (
                    " It exited normally without serving any step: is this a QA worker build, not the normal game?"
                    if self.proc.returncode == 0
                    else ""
                )
                raise RuntimeError(
                    f"Engine worker exited during startup (code {self.proc.returncode}).{hint} Output: {out[-400:]}"
                )
            if self.shm.buffer.slot.slot_flags & int(SlotFlags.WORKER_READY):
                return
            time.sleep(0.01)
        raise TimeoutError(f"Engine worker {self.worker_idx} did not set WORKER_READY within {self.config.startup_timeout_s}s")

    def start(self) -> None:
        self.launch()
        self.wait_ready()

    def _send(self, cmd: ActionCmd, timeout_s: float) -> None:
        self._pending_seq = self.shm.buffer.write_action(cmd, strict_scripts=self.config.strict_scripts)
        self._pending_deadline = time.perf_counter() + timeout_s

    def _wait_ack(self) -> None:
        # The clock starts at `_send`, so waiting for one slow worker never extends another one's limit.
        self.shm.wait_for_ack(
            self._pending_seq,
            timeout_s=self._pending_deadline - time.perf_counter(),
            proc=self.proc,
        )

    def begin_reset(self, *, seed: int | None = None) -> None:
        """Ask a running worker for a cold reset without waiting for it."""
        if seed is not None:
            self.set_seed(seed)
        self.cmd_ring.clear()
        self.shm.buffer.slot.skip_view = 0
        self.shm.buffer.slot.episode_seed = self._seed
        self.shm.buffer.slot.reset_requested = 1
        # A cold reset reloads the map, so it gets the startup limit.
        self._send(ActionCmd(step_ticks=1), self.config.startup_timeout_s)

    def finish_reset(self) -> tuple[Observation, dict[str, Any]]:
        try:
            self._wait_ack()
        finally:
            self.shm.buffer.slot.reset_requested = 0

        obs = self.shm.buffer.read_observation()
        tel = self.shm.buffer.read_oracle_telemetry()
        map_stem = tel.map_stem or self.config.initial_map
        self.taint_tracker.on_cold_reset(map_stem)
        self.watchdogs.reset()
        self._visited_cells = {tel.spatial_cell_hash}
        return obs, {
            "map_stem": map_stem,
            "episode_seed": self._seed,
            "tainted": False,
            "newly_tainted": False,
            "taint_flags": 0,
            "cell_key": tel.spatial_cell_hash,
            "findings": [],
            "trailing_trace": [],
        }

    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if not self.is_running:
            self.start()
        self.begin_reset(seed=seed)
        return self.finish_reset()

    def crash_finding(self, exc: Exception) -> BugFinding:
        """Describe a crash or hang from the last state the worker shared. Call before `recover()`."""
        self.crash_count += 1
        last_obs = self.shm.buffer.read_observation()
        last_tel = self.shm.buffer.read_oracle_telemetry()
        exit_code = self.proc.poll() if self.proc is not None else -1
        return BugFinding(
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

    def recover(self) -> Observation:
        """
        Restart after a crash and return the first observation of the new episode.

        Disables the worker, and returns its last observation, when every attempt fails.
        """
        last_error: Exception | None = None
        for _ in range(max(1, self.config.max_restart_attempts)):
            try:
                self.start()
                obs, _ = self.reset()
                return obs
            except (OSError, RuntimeError, TimeoutError) as exc:
                last_error = exc
        self.stop(unlink_shm=False)
        self.disabled_reason = str(last_error)
        _LOG.warning("Engine worker %d disabled: %s", self.worker_idx, self.disabled_reason)
        return self.shm.buffer.read_observation()

    def sample_random_action(self) -> ActionCmd:
        btns = [0, int(ButtonMask.FORWARD), int(ButtonMask.JUMP), int(ButtonMask.USE), int(ButtonMask.ATTACK1)]
        return ActionCmd(
            forward_move=float(self._rng.uniform(-0.2, 1.0)),
            side_move=float(self._rng.uniform(-0.5, 0.5)),
            delta_yaw_deg=float(self._rng.uniform(-10.0, 10.0)),
            button_mask=int(self._rng.choice(btns)),
        )

    def begin_step(self, action: ActionCmd) -> None:
        """Send one action without waiting. Follow with `finish_step()`."""
        cmd = action.clamped()
        self._pending_cmd = cmd
        self._pending_error = None
        if self.disabled_reason is not None:
            return
        self.cmd_ring.append(cmd)
        if not self.is_running:
            code = self.proc.returncode if self.proc is not None else None
            self._pending_error = RuntimeError(f"Worker process exited unexpectedly with code {code}")
            return
        self._send(cmd, self.config.step_timeout_s)

    def step(self, action: ActionCmd) -> tuple[Observation, float, bool, dict[str, Any]]:
        if self.proc is None and self.disabled_reason is None:
            self.start()
        self.begin_step(action)
        return self.finish_step()

    def place(
        self, origin: Sequence[float], velocity: Sequence[float], yaw_deg: float, pitch_deg: float, *, ducking: bool = False
    ) -> None:
        """Put the player at an exact place. The engine marks such a run as tainted until the next reset."""
        if not self.shm.buffer.slot.slot_flags & int(SlotFlags.CAN_PLACE):
            raise RuntimeError("This gsr_qa_worker cannot place the player. Build it from a newer GoldSrc Reborn")
        self.shm.buffer.slot.skip_view = 0  # show the new place, and everything after it
        self._pending_seq = self.shm.buffer.write_place(origin, velocity, yaw_deg, pitch_deg, ducking=ducking)
        self._pending_deadline = time.perf_counter() + self.config.step_timeout_s
        try:
            self._wait_ack()
        finally:
            self.shm.buffer.slot.reset_requested = 0

    def send_replayed(self, cmd: ActionCmd, *, last: bool) -> None:
        self.shm.buffer.slot.skip_view = 0 if last else 1
        self._send(cmd, self.config.step_timeout_s)

    def replayed(self) -> bool:
        """Whether the last `send_replayed` was carried out. Raises when the engine died or hangs."""
        slot = self.shm.buffer.slot
        if int(slot.ack_seq) >= self._pending_seq:
            slot.skip_view = 0
            return True
        if not self.is_running:
            raise RuntimeError("Worker process exited during a replay")
        if time.perf_counter() > self._pending_deadline:
            raise TimeoutError("Worker process hangs during a replay")
        return False

    def _disabled_step(self) -> tuple[Observation, float, bool, dict[str, Any]]:
        tel = self.shm.buffer.read_oracle_telemetry()
        return self.shm.buffer.read_observation(), 0.0, True, {
            "map_stem": tel.map_stem,
            "episode_seed": self._seed,
            "sim_tick": tel.total_sim_ticks,
            "cell_key": tel.spatial_cell_hash,
            "novelty": 0.0,
            "phi_prev": 0.0,
            "phi_next": 0.0,
            "milestone_reached": False,
            "tainted": True,
            "newly_tainted": False,
            "taint_flags": 0,
            "findings": [],
            "trailing_trace": [],
            "snapshot": b"",
            "worker_disabled": True,
        }

    def finish_step(self) -> tuple[Observation, float, bool, dict[str, Any]]:
        if self.disabled_reason is not None:
            return self._disabled_step()
        cmd = self._pending_cmd
        assert cmd is not None, "begin_step() must be called first"
        try:
            if self._pending_error is not None:
                raise self._pending_error
            self._wait_ack()
            assert self.proc is not None
            if self.proc.poll() is not None and self.proc.returncode != 0:
                raise RuntimeError(f"Worker process crashed after step with code {self.proc.returncode}")
        except (TimeoutError, RuntimeError) as exc:
            crash_finding = self.crash_finding(exc)
            last_tel = self.shm.buffer.read_oracle_telemetry()
            exit_code = self.proc.poll() if self.proc is not None else -1
            crash_trace = list(self.cmd_ring)
            # Kept out of the finding, because exported reports must not contain local paths.
            output = "" if self._output is None else (
                self._output.finish() if exit_code is not None else self._output.text()
            )
            obs = self.recover()
            return obs, 0.0, True, {
                "map_stem": last_tel.map_stem,
                "episode_seed": self._seed,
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
                "worker_output": output,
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
            "episode_seed": self._seed,
            "sim_tick": tel.total_sim_ticks,
            "cell_key": tel.spatial_cell_hash,
            "novelty": 1.0 if (is_novel and not is_tainted) else 0.0,
            "phi_prev": 0.0,
            "phi_next": 0.0,
            "milestone_reached": milestone,
            "tainted": is_tainted,
            "newly_tainted": newly_tainted,
            "taint_flags": active_mask,
            "interactions": tel.interaction_count,
            "items": tel.items_taken_count,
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
            if self._output is not None:
                self._output.close()
                self._output = None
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

    @property
    def disabled_workers(self) -> list[int]:
        return [w.worker_idx for w in self.workers if w.disabled_reason is not None]

    def _reset_workers(self, workers: list[EngineWorkerHandle]) -> tuple[dict[int, Observation], dict[int, BugFinding]]:
        """Reset running workers at the same time. Restarts those that crash and returns the findings."""
        for w in workers:
            w.begin_reset()
        out: dict[int, Observation] = {}
        crashes: dict[int, BugFinding] = {}
        for w in workers:
            try:
                out[w.worker_idx], _ = w.finish_reset()
            except (RuntimeError, TimeoutError) as exc:
                crashes[w.worker_idx] = w.crash_finding(exc)
                out[w.worker_idx] = w.recover()
        return out, crashes

    def reset(self, *, seed: int | None = None) -> list[Observation]:
        """Start missing workers and reset all of them. A worker that cannot start at all raises."""
        for idx, w in enumerate(self.workers):
            w.disabled_reason = None
            if seed is not None:
                w.set_seed(seed + idx * 7919)
        fresh = [w for w in self.workers if not w.is_running]
        for w in fresh:
            w.launch()
        for w in fresh:
            w.wait_ready()
        obs, crashes = self._reset_workers(self.workers)
        for idx, finding in crashes.items():
            _LOG.warning("Engine worker %d crashed during its first reset: %s", idx, finding.summary)
        self._raise_if_all_disabled()
        return [obs[w.worker_idx] for w in self.workers]

    def replay(
        self,
        traces: Sequence[Sequence[ActionCmd] | None],
        on_step: Callable[[int, int, EngineWorkerHandle], bool] | None = None,
    ) -> tuple[list[Observation], list[ReplayOutcome]]:
        """
        Replay one recorded trace per worker, right after `reset()`. `None` leaves that worker alone.

        Equal inputs give equal episodes, so this returns to a recorded position without savestates.
        The view is only computed at the end. `on_step(worker index, step, worker)` can end a replay
        early by returning True.
        """
        outcomes = [ReplayOutcome(arrived=not trace and w.disabled_reason is None) for w, trace in zip(self.workers, traces)]
        active = [i for i, w in enumerate(self.workers) if traces[i] and w.disabled_reason is None]
        for i in active:
            self.workers[i].send_replayed(traces[i][0], last=len(traces[i]) == 1)
        while active:
            waiting = []
            for i in active:
                worker, trace, outcome = self.workers[i], traces[i], outcomes[i]
                assert trace is not None
                try:
                    if not worker.replayed():
                        waiting.append(i)
                        continue
                except (RuntimeError, TimeoutError) as exc:
                    outcome.crash = worker.crash_finding(exc)
                    worker.recover()
                    continue
                stop = on_step is not None and on_step(i, outcome.steps, worker)
                outcome.steps += 1
                if stop or outcome.steps == len(trace):
                    outcome.arrived = outcome.steps == len(trace)
                    continue
                worker.send_replayed(trace[outcome.steps], last=outcome.steps == len(trace) - 1)
                waiting.append(i)
            active = waiting
        self._raise_if_all_disabled()
        for worker, trace, outcome in zip(self.workers, traces, outcomes):
            if trace and outcome.arrived:
                worker.taint_tracker.update(worker.shm.buffer.read_oracle_telemetry())
        return [w.shm.buffer.read_observation() for w in self.workers], outcomes

    def _raise_if_all_disabled(self) -> None:
        if len(self.disabled_workers) == self.num_envs:
            raise RuntimeError(f"All {self.num_envs} engine workers failed to restart: {self.workers[0].disabled_reason}")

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

        # Send to every worker before waiting for any, so all engines simulate at the same time.
        for w, act in zip(self.workers, actions):
            w.begin_step(act)

        to_reset: list[EngineWorkerHandle] = []
        for idx, w in enumerate(self.workers):
            obs, rew, done, info = w.finish_step()
            crashed = any(f.rule_id == "L1_ENGINE_WORKER_CRASH" for f in info["findings"])
            if done and not crashed and w.disabled_reason is None:
                info["terminal_observation"] = obs
                to_reset.append(w)
            next_obs.append(obs)
            rewards[idx] = rew
            dones[idx] = done
            infos.append(info)

        reset_obs, crashes = self._reset_workers(to_reset)
        for idx, obs in reset_obs.items():
            next_obs[idx] = obs
        for idx, finding in crashes.items():
            infos[idx]["findings"].append(finding)
        self._raise_if_all_disabled()

        return next_obs, rewards, dones, infos

    def close(self) -> None:
        for w in self.workers:
            w.stop(unlink_shm=True)
