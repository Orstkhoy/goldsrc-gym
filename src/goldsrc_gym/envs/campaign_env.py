"""
Rank 4: Real campaign maps as a learning task.

Wraps `EngineWorkerPool`, gives a reward for exploring, and turns observations into arrays. All
workers play for the same time and then restart together. The agent also gets a small map of where
it has already been, which is what a player remembers. It never sees oracle counters.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.live_run import LiveRun
from goldsrc_gym.envs.worker_pool import EngineWorkerPool
from goldsrc_gym.types import ActionCmd, BugFinding, ButtonMask, LocomotionFlags, Observation

CELL_UNITS = 64.0
MEMORY_CELLS = 11  # the memory map covers 11 x 11 cells around the player, turned with the view
VIEW_SHAPE = (4, 18, 32)  # depth, world, movable or usable brush, character
MEMORY_SHAPE = (1, MEMORY_CELLS, MEMORY_CELLS)
BODY_SIZE = 14

# One choice per row and decision: forward, sideways, turn, look up or down, button
FORWARD = (0.0, 1.0, -1.0)
SIDE = (0.0, 1.0, -1.0)
YAW_DEG = (0.0, 8.0, -8.0, 30.0, -30.0)
PITCH_DEG = (0.0, 12.0, -12.0)
BUTTONS = (
    0,
    int(ButtonMask.JUMP),
    int(ButtonMask.DUCK),
    int(ButtonMask.JUMP | ButtonMask.DUCK),
    int(ButtonMask.USE),
    int(ButtonMask.ATTACK1),
)
ACTION_SIZES = (len(FORWARD), len(SIDE), len(YAW_DEG), len(PITCH_DEG), len(BUTTONS))


@dataclass(slots=True)
class CampaignRewards:
    new_cell: float = 0.1
    new_map: float = 3.0
    death: float = -1.0


@dataclass(slots=True)
class CampaignObs:
    view: np.ndarray  # float32 (N, *VIEW_SHAPE)
    memory: np.ndarray  # float32 (N, *MEMORY_SHAPE)
    body: np.ndarray  # float32 (N, BODY_SIZE)


@dataclass(slots=True)
class EpisodeStats:
    cells: int
    maps: tuple[str, ...]
    died: bool


@dataclass(slots=True)
class _Player:
    """What one worker's player has done in the current episode."""

    visited: dict[tuple[str, int, int, int], int] = field(default_factory=dict)
    maps: list[str] = field(default_factory=list)
    steps_since_new: int = 0
    trace: list[ActionCmd] = field(default_factory=list)


def _cell(obs: Observation) -> tuple[int, int, int]:
    x, y, z = np.floor(obs.origin_g / CELL_UNITS).astype(int)
    return int(x), int(y), int(z)


def decode_action(choice: np.ndarray, step_ticks: int) -> ActionCmd:
    forward, side, yaw, pitch, button = (int(c) for c in choice)
    return ActionCmd(
        forward_move=FORWARD[forward],
        side_move=SIDE[side],
        delta_yaw_deg=YAW_DEG[yaw],
        delta_pitch_deg=PITCH_DEG[pitch],
        button_mask=BUTTONS[button],
        step_ticks=step_ticks,
    )


class CampaignEnv:
    """`N` engines playing the same map from a cold start for `episode_steps` decisions."""

    def __init__(
        self,
        pool: EngineWorkerPool,
        *,
        episode_steps: int = 750,
        step_ticks: int = 8,
        rewards: CampaignRewards | None = None,
        live: LiveRun | None = None,
        atlas: Atlas | None = None,
    ) -> None:
        self.pool = pool
        self.atlas = atlas
        self.live = live
        self.num_envs = pool.num_envs
        self.episode_steps = int(episode_steps)
        self.step_ticks = int(step_ticks)
        self.rewards = rewards or CampaignRewards()
        self.finished: list[EpisodeStats] = []
        # First finding of each kind per place, with every action since the cold start
        self.findings: dict[tuple[str, str, tuple[int, ...]], tuple[BugFinding, list[ActionCmd]]] = {}
        self._players: list[_Player] = []
        self._earlier: list[set[tuple[str, int, int, int]]] = []  # places from before a death in this episode
        self._steps = 0

    def reset(self) -> CampaignObs:
        observations = self.pool.reset()
        self._steps = 0
        self._players = [_Player() for _ in range(self.num_envs)]
        self._earlier = [set() for _ in range(self.num_envs)]
        stems = [w.shm.buffer.read_oracle_telemetry().map_stem for w in self.pool.workers]
        for player, obs, stem in zip(self._players, observations, stems):
            self._visit(player, obs, stem)
        return self._encode(observations)

    def step(self, choices: np.ndarray) -> tuple[CampaignObs, np.ndarray, np.ndarray, bool]:
        """
        Apply one row of `ACTION_SIZES` choices per worker.

        Returns `(obs, rewards, died, time_up)`. After `time_up`, call `reset()`.
        """
        commands = [decode_action(c, self.step_ticks) for c in choices]
        for player, cmd in zip(self._players, commands):
            player.trace.append(cmd)
        observations, _, dones, infos = self.pool.step(commands)
        self._steps += 1
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        for i, info in enumerate(infos):
            player = self._players[i]
            for finding in info["findings"]:
                place = tuple(int(v // 128) if np.isfinite(v) else 0 for v in finding.origin_g)
                self.findings.setdefault((finding.map_stem, finding.rule_id, place), (finding, list(player.trace)))
            if info.get("worker_disabled"):
                continue
            # The pool has already restarted a finished worker, so look at its last state instead
            last = info.get("terminal_observation", observations[i])
            rewards[i] = self._visit(player, last, info["map_stem"])
            if self.atlas is not None:
                self._draw(self.atlas, info["map_stem"], last)
            if dones[i]:
                rewards[i] += self.rewards.death
                self._finish(player, died=True)
                self._earlier[i] |= player.visited.keys()
                self._players[i] = player = _Player()
                stem = self.pool.workers[i].shm.buffer.read_oracle_telemetry().map_stem
                self._visit(player, observations[i], stem)
        if self.atlas is not None:
            self.atlas.save()
        if self.live is not None:
            self._report(self.live)
        time_up = self._steps >= self.episode_steps
        if time_up:
            for player in self._players:
                self._finish(player, died=False)
        return self._encode(observations), rewards, dones, time_up

    @property
    def steps_played(self) -> int:
        """Decisions so far in the current episode."""
        return self._steps

    def visited(self, engine: int) -> Mapping[tuple[str, int, int, int], int]:
        """Map and cell of every place in the current life of one engine's player, and how often he was there."""
        return self._players[engine].visited

    def places_per_engine(self) -> list[int]:
        """How many different places each engine's player has seen in the current episode, over all its lives."""
        return [len(before | player.visited.keys()) for before, player in zip(self._earlier, self._players)]

    @staticmethod
    def _draw(atlas: Atlas, stem: str, obs: Observation) -> None:
        depth = obs.ray_depth_q16[::2, ::2].astype(np.float32) * (4096.0 / 65535.0)
        x, y, z = (float(v) for v in obs.origin_g)
        yaw, pitch = (float(v) for v in obs.view_angles_deg)
        atlas.extend(stem, (x, y, z), yaw, pitch, depth, obs.ray_mat_entity[::2, ::2] & 0x0F)

    def _report(self, live: LiveRun) -> None:
        live.tick(
            episode_step=self._steps,
            engines=[
                {
                    "places": len(player.visited),
                    "maps": player.maps,
                    "since_new": player.steps_since_new,
                    "crashes": worker.crash_count,
                    "disabled": worker.disabled_reason is not None,
                }
                for player, worker in zip(self._players, self.pool.workers)
            ],
            bugs=[
                {"rule": f.rule_id, "map": f.map_stem, "summary": f.summary, "at": [round(v) for v in f.origin_g]}
                for f, _ in self.findings.values()
            ],
        )

    def _finish(self, player: _Player, *, died: bool) -> None:
        self.finished.append(EpisodeStats(cells=len(player.visited), maps=tuple(player.maps), died=died))

    def _visit(self, player: _Player, obs: Observation, stem: str) -> float:
        reward = 0.0
        if stem not in player.maps:
            if player.maps:
                reward += self.rewards.new_map
            player.maps.append(stem)
        key = (stem, *_cell(obs))
        count = player.visited.get(key, 0)
        player.visited[key] = count + 1
        if count == 0:
            player.steps_since_new = 0
            if len(player.visited) > 1:
                reward += self.rewards.new_cell
        else:
            player.steps_since_new += 1
        return reward

    def _encode(self, observations: list[Observation]) -> CampaignObs:
        n = self.num_envs
        out = CampaignObs(
            view=np.zeros((n, *VIEW_SHAPE), dtype=np.float32),
            memory=np.zeros((n, *MEMORY_SHAPE), dtype=np.float32),
            body=np.zeros((n, BODY_SIZE), dtype=np.float32),
        )
        half = MEMORY_CELLS // 2
        ahead, right = np.meshgrid(np.arange(half, -half - 1, -1), np.arange(-half, half + 1), indexing="ij")
        for i, (obs, player) in enumerate(zip(observations, self._players)):
            depth = obs.ray_depth_q16[::2, ::2].astype(np.float32) * (4096.0 / 65535.0)
            kind = obs.ray_mat_entity[::2, ::2] & 0x0F
            out.view[i, 0] = np.log1p(depth / 16.0) / np.log1p(256.0)
            for channel in (1, 2, 3):
                out.view[i, channel] = kind == channel

            yaw = np.radians(obs.view_angles_deg[0])
            cos, sin = float(np.cos(yaw)), float(np.sin(yaw))
            xs = np.floor(obs.origin_g[0] / CELL_UNITS + ahead * cos + right * sin).astype(int)
            ys = np.floor(obs.origin_g[1] / CELL_UNITS + ahead * sin - right * cos).astype(int)
            z = _cell(obs)[2]
            stem = player.maps[-1]
            counts = [player.visited.get((stem, x, y, z), 0) for x, y in zip(xs.flat, ys.flat)]
            out.memory[i, 0] = np.minimum(np.log1p(np.array(counts, dtype=np.float32)), 4.0).reshape(xs.shape) / 4.0

            vx, vy, vz = (float(v) / 320.0 for v in obs.velocity_g)
            flags = obs.locomotion_flags
            out.body[i] = (
                vx * cos + vy * sin,
                vx * sin - vy * cos,
                np.clip(vz, -3.0, 3.0),
                obs.view_angles_deg[1] / 90.0,
                bool(flags & LocomotionFlags.ON_GROUND),
                bool(flags & LocomotionFlags.DUCKING),
                bool(flags & LocomotionFlags.ON_LADDER),
                bool(flags & LocomotionFlags.IN_WATER),
                bool(flags & LocomotionFlags.HAS_SUIT),
                obs.health / 100.0,
                min(obs.damage_amount, 100.0) / 100.0,
                obs.active_weapon_id > 0,
                min(player.steps_since_new, 100) / 100.0,
                obs.origin_g[2] / CELL_UNITS - z,
            )
        return out

    def close(self) -> None:
        self.pool.close()
