"""
Rank 7 — `goldsrc-gym` Command-Line Interface (`doctor`, `list-gyms`, `verify-abi`, `bench`, `ingest-video`).
"""

from __future__ import annotations

import argparse
import ctypes
import pathlib
import platform
import sys
import time
import numpy as np

from goldsrc_gym.agents.ppo_lstm_torch import is_torch_available
from goldsrc_gym.envs.vec_env import GoldSrcVectorEnv
from goldsrc_gym.procedural_gyms.specs import list_procedural_gyms
from goldsrc_gym.protocol.shm_layout import (
    EXPECTED_BLOCK_OFFSETS,
    EXPECTED_SLOT_SIZE,
    QaShmSlot,
)
from goldsrc_gym.video_priors.ingest_longplay import default_video_cache_dir, encode_frames_to_cache


def _cmd_doctor() -> int:
    print("GoldSrc Gym Environment Diagnostics")
    print(f"  Python          : {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"  NumPy           : {np.__version__}")
    print(f"  PyTorch (opt)   : {'installed' if is_torch_available() else 'not installed (pip install .[rl])'}")
    print(f"  QaShmSlot Size  : {ctypes.sizeof(QaShmSlot)} bytes (expected {EXPECTED_SLOT_SIZE})")
    print(f"  Video Cache Dir : {default_video_cache_dir()}")
    print(f"  Procedural Gyms : {len(list_procedural_gyms())} clean-room chambers ready")
    return 0


def _cmd_list_gyms() -> int:
    for spec in list_procedural_gyms():
        print(f"  {spec.gym_id:<22} | max_steps={spec.max_episode_steps:<3} | {spec.title}: {spec.mechanic}")
    return 0


def _cmd_verify_abi() -> int:
    actual = ctypes.sizeof(QaShmSlot)
    if actual != EXPECTED_SLOT_SIZE or actual % 64 != 0:
        print(f"[FAIL] QaShmSlot sizeof={actual}, expected {EXPECTED_SLOT_SIZE}", file=sys.stderr)
        return 1
    for fname, expected_off in EXPECTED_BLOCK_OFFSETS.items():
        got = getattr(QaShmSlot, fname).offset
        if got != expected_off:
            print(f"[FAIL] Field {fname} offset={got}, expected {expected_off}", file=sys.stderr)
            return 1
    print(f"[PASS] QaShmSlot ABI verified ({actual} bytes, 64B cache-line aligned).")
    return 0


def _cmd_bench(workers: int, steps: int, gym_id: str) -> int:
    vec = GoldSrcVectorEnv(num_envs=workers, gym_id=gym_id, seed=42)
    try:
        vec.reset()
        actions = vec.sample_random_actions()
        t0 = time.perf_counter()
        rounds = max(1, steps // workers)
        for _ in range(rounds):
            vec.step(actions)
        elapsed = max(1e-6, time.perf_counter() - t0)
        total_agent_steps = rounds * workers
        sps = total_agent_steps / elapsed
        sim_hz = sps * 4.0
        print(
            f"[BENCH] gym={gym_id} workers={workers} agent_steps={total_agent_steps} "
            f"elapsed={elapsed:.3f}s -> {sps:,.0f} agent_steps/s ({sim_hz:,.0f} physics_ticks/s)"
        )
    finally:
        vec.close()
    return 0


def _cmd_ingest_video(video_path: str, stride: int, cache_dir: str | None) -> int:
    src = pathlib.Path(video_path).expanduser().resolve()
    if not src.exists():
        print(f"[ERROR] Video file not found: {src}", file=sys.stderr)
        return 1
    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        print(
            "[ERROR] PyAV (`av`) is required to decode MP4 video files. Install `pip install \"goldsrc-gym[video]\"`.",
            file=sys.stderr,
        )
        return 1

    frames: list[np.ndarray] = []
    with av.open(str(src)) as container:
        for frame in container.decode(video=0):
            rgb = frame.reformat(width=160, height=120, format="rgb24").to_ndarray()
            frames.append(rgb)

    arr = np.stack(frames, axis=0)
    out_dir = pathlib.Path(cache_dir).expanduser().resolve() if cache_dir else None
    pacing, npz_path = encode_frames_to_cache(arr, clip_label=src.stem, cache_dir=out_dir, stride=stride)
    if not pacing.accepted or npz_path is None:
        print(f"[REJECTED] {pacing.reason}", file=sys.stderr)
        return 1
    print(f"[OK] Encoded {arr.shape[0]} frames -> {npz_path} ({pacing.reason})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="goldsrc-gym", description="GoldSrc Gym RL & Automated QA CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect Python, SHM ABI, and optional ML dependencies")
    sub.add_parser("list-gyms", help="List all 8 clean-room procedural Half-Life skill gyms")
    sub.add_parser("verify-abi", help="Verify QaShmSlot 64-byte cache-aligned binary layout")

    p_bench = sub.add_parser("bench", help="Benchmark vectorized Shared-Memory procedural gym throughput")
    p_bench.add_argument("--workers", type=int, default=8)
    p_bench.add_argument("--steps", type=int, default=2000)
    p_bench.add_argument("--gym", default="crouch_jump")

    p_vid = sub.add_parser("ingest-video", help="Decode casual longplay MP4 into untracked ~/.cache/goldsrc-gym/videos/")
    p_vid.add_argument("video_path", help="Local path to casual playthrough .mp4")
    p_vid.add_argument("--stride", type=int, default=4)
    p_vid.add_argument("--cache-dir", default=None)

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "list-gyms":
        return _cmd_list_gyms()
    if args.command == "verify-abi":
        return _cmd_verify_abi()
    if args.command == "bench":
        return _cmd_bench(args.workers, args.steps, args.gym)
    if args.command == "ingest-video":
        return _cmd_ingest_video(args.video_path, args.stride, args.cache_dir)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
