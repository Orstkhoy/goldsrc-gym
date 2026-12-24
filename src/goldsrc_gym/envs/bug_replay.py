"""
Rank 4: Replays exported bug bundles in the procedural rooms.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import pathlib

from goldsrc_gym.envs.single_env import GoldSrcGymEnv
from goldsrc_gym.procedural_gyms.specs import FaultInjectionConfig
from goldsrc_gym.types import ActionCmd


def finding_reproduces(
    rule_id: str,
    trace: Sequence[ActionCmd],
    *,
    gym_id: str,
    seed: int,
    start_snapshot: bytes | None = None,
    faults: FaultInjectionConfig | None = None,
) -> bool:
    """Whether `trace` triggers watchdog `rule_id` from the given starting point."""
    env = GoldSrcGymEnv(gym_id=gym_id, seed=seed, faults=faults)
    try:
        env.reset(seed=seed)
        if start_snapshot:
            env.restore_snapshot(start_snapshot)
        for cmd in trace:
            _, _, done, info = env.step(cmd)
            if any(f.rule_id == rule_id for f in info["findings"]):
                return True
            if done:
                return False
        return False
    finally:
        env.close()


def replay_bug_bundle(path: pathlib.Path) -> bool:
    """Replay a `.json` bundle exported from a procedural room, using only what the file contains."""
    bundle = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if bundle.get("schema") != "goldsrc-gym.bug-bundle.v2":
        raise ValueError(f"Unsupported bug bundle schema {bundle.get('schema')!r}")
    snapshot = bundle["start_snapshot"]
    return finding_reproduces(
        bundle["finding"]["rule_id"],
        [ActionCmd(**cmd) for cmd in bundle["minimal_trace"]],
        gym_id=bundle["finding"]["map_stem"],
        seed=bundle["seed"],
        start_snapshot=snapshot.encode("utf-8") if snapshot else None,
        faults=FaultInjectionConfig(**bundle["faults"]),
    )
