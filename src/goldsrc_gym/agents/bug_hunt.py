"""
Rank 6: Plays map after map, and sends every alarm through the bug lab.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import pathlib
import time
from typing import Protocol

import numpy as np

from goldsrc_gym.agents.players import Chooser, curious_player, mixed_player, play, random_player, scripted_player
from goldsrc_gym.envs.atlas import Atlas
from goldsrc_gym.envs.bug_lab import BugLab, engine_build_id
from goldsrc_gym.envs.bug_store import BugReport, BugStore
from goldsrc_gym.envs.campaign_env import CampaignEnv, CampaignObs
from goldsrc_gym.envs.live_run import LiveRun
from goldsrc_gym.envs.worker_pool import EngineWorkerConfig, EngineWorkerPool, split_game_dir

SINGLE_PLAYER_MAPS = ("t0a0*.bsp", "c[0-5]a*.bsp")
ROUND_SECONDS = 120.0  # normal rounds take well under a minute. A map that crawls must not eat the whole night


class Learner(Protocol):
    """A bot that gets better from hunt to hunt, see `hunt_learner.HuntLearner`. Hunting works without PyTorch."""

    def take_seats(self, first: int, step: int) -> Chooser: ...
    def saw(self, rewards: np.ndarray, died: np.ndarray) -> None: ...
    def learn(self, last: CampaignObs, *, broken_engines: Sequence[int] = ()) -> bool: ...


@dataclass(slots=True)
class HuntResult:
    maps_played: int = 0
    game_seconds: float = 0.0
    alarms: int = 0
    new_bugs: list[str] = field(default_factory=list)
    known_again: int = 0
    discarded: list[str] = field(default_factory=list)
    failed_maps: dict[str, str] = field(default_factory=dict)
    places: dict[str, list[float]] = field(default_factory=dict)  # per kind of player: places found in each round


def single_player_maps(game_dir: pathlib.Path) -> list[str]:
    """All campaign and Hazard Course maps of the local installation, in story order of their names."""
    base, mod = split_game_dir(game_dir)
    folder = base / mod / "maps"
    return [p.stem.lower() for pattern in SINGLE_PLAYER_MAPS for p in sorted(folder.glob(pattern))]


def hunt(
    config: EngineWorkerConfig,
    maps: Sequence[str],
    store: BugStore,
    *,
    seconds: float,
    rounds: int | None = None,
    workers: int = 16,
    episode_steps: int = 750,
    seed: int = 0,
    policy: Callable[[int], Chooser] | None = None,
    learner: Learner | None = None,
    live: LiveRun | None = None,
    atlas: Atlas | None = None,
    enough: Callable[[BugReport], bool] = lambda _report: False,
    on_new_bug: Callable[[BugReport], None] = lambda _report: None,
    say: Callable[[str], None] = print,
) -> HuntResult:
    """
    Go through `maps` again and again, with different players each time, until the time is up,
    `rounds` are done, or a new report is `enough`. A `learner` plays along and trains after every round.
    """
    if not maps:
        raise ValueError("No maps to play")
    assert config.engine_binary is not None
    build = engine_build_id(config.engine_binary)
    result = HuntResult()
    started = time.perf_counter()
    turn = 0

    def stopped() -> bool:
        if rounds is not None and turn >= rounds * len(maps):
            return True
        return time.perf_counter() - started >= seconds or (live is not None and live.stop_requested)

    while not stopped():
        map_stem = maps[turn % len(maps)]
        round_seed = seed + turn
        turn += 1
        config.initial_map = map_stem
        pool = EngineWorkerPool(workers, config, seed=round_seed)
        try:
            if live is not None:
                live.publish(
                    status="hunting",
                    map=map_stem,
                    segments=[w.shm_name for w in pool.workers],
                    engines=[],
                    bugs=[],
                    maps_played=result.maps_played,
                    maps_total=len(maps),
                    seconds_left=max(0.0, seconds - (time.perf_counter() - started)),
                )
            env = CampaignEnv(pool, episode_steps=episode_steps, live=live, atlas=atlas)
            players = {
                "script": scripted_player(round_seed), "random": random_player(round_seed), "hands": curious_player(round_seed),
            }
            if policy is not None:
                players["trained"] = policy(round_seed)
            if learner is not None:
                players["learner"] = learner.take_seats(len(players), len(players) + 1)
            last: list[CampaignObs] = []

            def on_step(obs: CampaignObs, rewards: np.ndarray, died: np.ndarray) -> None:
                last[:] = [obs]
                if learner is not None:
                    learner.saw(rewards, died)

            play(env, mixed_player(list(players.values())), seconds=ROUND_SECONDS, on_step=on_step)
            places = env.places_per_engine()
            for k, name in enumerate(players):
                if seats := places[k :: len(players)]:
                    result.places.setdefault(name, []).append(float(np.mean(seats)))
            if learner is not None and last:
                if live is not None:
                    live.publish(status="learning")
                learner.learn(last[0], broken_engines=pool.disabled_workers)
            if atlas is not None:
                atlas.save(force=True)
            result.maps_played += 1
            result.game_seconds += workers * env.steps_played * env.step_ticks * 0.01

            lab = BugLab(pool, engine_build=build)
            for finding, trace in env.findings.values():
                if live is not None and live.stop_requested:
                    break
                result.alarms += 1
                known = store.find(finding.rule_id, finding.map_stem, finding.origin_g)
                if known is not None:
                    store.saw_again(known)
                    result.known_again += 1
                    continue

                def stage(name: str) -> None:
                    if live is not None:
                        live.publish(status=f"lab: {name}")

                report = lab.examine(finding, trace, map_stem, stage)
                if isinstance(report, str):
                    reason = f"{finding.rule_id} on {finding.map_stem}: {report}"
                    result.discarded.append(reason)
                    store.log_discarded(
                        rule=finding.rule_id, map=finding.map_stem, at=[round(v) for v in finding.origin_g], reason=report
                    )
                    say(f"[THROWN AWAY] {reason}")
                    continue
                kept = store.add(report)
                if kept is not report:  # the shortened recording led back to a place that is already stored
                    result.known_again += 1
                    say(f"[KNOWN] {kept.title} on {kept.map} happens again")
                    continue
                result.new_bugs.append(kept.id)
                say(f"[BUG] {kept.title} on {kept.map}. {kept.severity}. {kept.escape} {kept.how}.")
                on_new_bug(kept)
                if enough(kept):
                    return result
        except (OSError, RuntimeError, TimeoutError) as exc:
            # One bad map must not end the night
            result.failed_maps[map_stem] = str(exc)[:300]
            say(f"[MAP FAILED] {map_stem}: {str(exc)[:200]}")
        finally:
            pool.close()
    return result
