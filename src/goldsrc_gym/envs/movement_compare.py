"""
Rank 4: Does in the engine what a person did in the original game, 8 ticks at a time.

For each short step, the player is put exactly where the person was. Then the recorded keys are pressed with the
recorded tick lengths, and the place where the engine ends is noted next to the place in the recording. Because every
step starts from the recording again, one difference cannot spoil what comes after it.
"""

from __future__ import annotations

import numpy as np

from goldsrc_gym.envs.demo_file import DemoPart
from goldsrc_gym.envs.worker_pool import EngineWorkerConfig, EngineWorkerHandle
from goldsrc_gym.oracle.movement import STEP
from goldsrc_gym.types import ActionCmd, ButtonMask, SlotFlags

TICKS = 8
RUN_SPEED = 400.0  # what the recorded key values are measured in
MAX_JUMP = 40.0  # units in one tick. More is a loaded game or a teleporter
KEYS = int(ButtonMask.ATTACK1 | ButtonMask.JUMP | ButtonMask.DUCK | ButtonMask.USE)
STANDING_EYE, DUCKED_EYE = 28.0, 12.0


def _turn(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def compare_part(part: DemoPart, config: EngineWorkerConfig, *, ticks: int = TICKS) -> np.ndarray:
    """All steps of one map as rows of `STEP`. Raises `RuntimeError` when the engine cannot place a player."""
    config.initial_map = part.map
    worker = EngineWorkerHandle(0, config)
    m = part.moments
    rows = []
    go_on_at, pause = 0, 100  # ticks
    try:
        worker.start()
        seen = worker.shm.buffer  # not its slot, because memory that somebody looks at cannot be closed
        jumps = np.abs(np.diff(m["origin"], axis=0)).max(axis=1, initial=0.0) > MAX_JUMP
        # The keys of a row lead to its place, so a step from row i uses the keys of the rows after it
        for i in range(1, len(m) - ticks, ticks):
            if i < go_on_at or jumps[i : i + ticks].any():
                continue
            first, last = m[i], m[i + ticks]
            during = m[i + 1 : i + ticks + 1]
            worker.place(first["origin"], first["velocity"], _turn(first["yaw"]), first["pitch"], ducking=first["eye"] < 20.0)
            yaw, pitch = float(first["yaw"]), float(first["pitch"])
            solid = False
            for tick in during:
                worker.send_replayed(_command(tick, yaw, pitch), last=False)
                while not worker.replayed():
                    pass
                yaw, pitch = float(tick["yaw"]), float(tick["pitch"])
                solid = solid or seen.slot.all_solid_ticks > 0
            if seen.slot.level_transition_count > 0 or seen.slot.slot_flags & int(SlotFlags.EPISODE_DONE):  # the player left the map or died
                # Somebody who waits next to a level change would leave again at once, so look away longer each time
                go_on_at, pause = i + pause, pause * 2
                worker.stop(unlink_shm=False)
                worker.start()
                continue
            seconds = during["ms"] / 1000.0
            by_speed = (during["velocity"] * seconds[:, None]).sum(axis=0)
            buttons = int(np.bitwise_or.reduce(during["buttons"]))
            rows.append(
                (
                    part.map, part.file,
                    first["origin"], first["velocity"], first["yaw"], first["pitch"],
                    last["origin"], last["velocity"], tuple(seen.slot.origin_g), tuple(seen.slot.velocity_g),
                    seconds.sum(), first["ground"] > 0, last["ground"] > 0, max(first["water"], during["water"].max()),
                    first["eye"] < DUCKED_EYE + 0.5, DUCKED_EYE + 0.5 < first["eye"] < STANDING_EYE - 0.5,
                    bool(first["buttons"] & ButtonMask.JUMP) and bool(buttons & ButtonMask.JUMP), buttons,
                    bool((np.abs(during["forward"]) + np.abs(during["side"]) > 10.0).any()),
                    during["health"].min() < first["health"],
                    np.linalg.norm(last["origin"] - first["origin"] - by_speed), solid,
                )
            )  # fmt: skip
    finally:
        worker.stop()
    return np.array(rows, dtype=STEP)


def _command(tick: np.void, yaw: float, pitch: float) -> ActionCmd:
    return ActionCmd(
        forward_move=float(tick["forward"]) / RUN_SPEED,
        side_move=float(tick["side"]) / RUN_SPEED,
        up_move=float(tick["up"]) / RUN_SPEED,
        delta_yaw_deg=_turn(float(tick["yaw"]) - yaw),
        delta_pitch_deg=float(tick["pitch"]) - pitch,
        button_mask=int(tick["buttons"]) & KEYS,
        step_ticks=1,
        fixed_dt=int(tick["ms"]) / 1000.0,
    )
