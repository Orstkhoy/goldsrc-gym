# Release Roadmap

> Back to [**Documentation Hub (`docs/README.md`)**](README.md) · Full historical release notes live in [**`../CHANGELOG.md`**](../CHANGELOG.md).

## Engineering Invariants (All Releases)
- **Strict Acyclic DAG:** `types` → `protocol` → `procedural_gyms` → `oracle` → `envs` → `video_priors` → `agents` → `panel` → `cli` (`python3 tools/preflight.py`).
- **C/Python Shared-Memory Lockstep:** `protocol/qa_shm_abi.h` and `src/goldsrc_gym/protocol/shm_layout.py` verified byte-for-byte (`python3 tools/check_shm_abi.py`).
- **Modular File Cap (`<= 900` Lines):** Every `.py` and `.h` file stays `<= 900` lines.
- **Zero Proprietary Assets or Media:** Zero Valve/mod binaries, maps, saves, demos, screenshots, or playthrough `.mp4`s in Git.
- **Green Multi-OS CI:** Linux and Windows test suites + native C `offsetof` verification must pass on every PR. macOS is paused until `goldsrc-reborn` `v1.0.0`, as in the engine.

---

## 1. Upcoming Milestones

### `v0.2.0` — Live `goldsrc-reborn` Integration (`gsr_qa_worker`) & Multi-Worker Subprocess Supervisor
- **Done on `main`:** `goldsrc-reborn` ships the worker program `gsr_qa_worker` with the `64x36` RayGrid ([goldsrc-reborn#122](https://github.com/Orstkhoy/goldsrc-reborn/pull/122), [#123](https://github.com/Orstkhoy/goldsrc-reborn/pull/123)). `EngineWorkerPool` runs it for `goldsrc-gym campaign` and `hunt`.
- **Still open in the engine:**
  1. Split `world_simulation.cpp` (`1,346` lines, limit `1,350`), then report `npc_script_stuck_tp` / `npc_script_timeout` and add `sv_strict_scripts 0/1`.
  2. Bit-exact `GSR_SAVE_V1` savestates (`spread_rng_`, `has_longjump`, `multisources_`, `pending_transition_`).
  3. Optional `160x120` rendered frames, surface classes, luminance, HUD counters and the control RPC.
- **Still open here:** scale the worker pool to 64+ parallel campaign workers.

### `v0.3.0` — Pre-Trained Procedural Checkpoints, PufferLib Cython Fast-Path & Full `c0a0`–`c2a4` Benchmarks
- Train and publish clean-room MIT baseline weights pre-trained exclusively on the 8 procedural BSP30 skill gyms (safe `safetensors` format).
- Benchmark autonomous zero-video `Go-Explore + LSTM-PPO` vs. `VPT + RayCLIP` video-accelerated runs from `c0a0` through Blast Pit (`c2a4*`), cataloging every discovered engine regression into `Orstkhoy/goldsrc-reborn` issues.

### `v0.4.0` — Vanilla Half-Life / Xash3D-FWGS Differential Oracle Adapter
- Ship an optional Metamod / server-client shim implementing `protocol/qa_shm_abi.h` for Xash3D-FWGS and retail Half-Life so `goldsrc-gym` can run differential trajectory comparisons across engines.

### `v1.0.0` — Complete `c0a0`–`c5a1` Self-Learning Campaign Benchmark & Modder QA CLI
- End-to-end Half-Life campaign learning & regression benchmark (`c0a0` through Nihilanth `c5a1`), one-command custom mod fuzzer (`goldsrc-gym audit-mod --game-dir <mod>`), and published benchmark whitepaper.

---

## 2. Shipped Milestones Index

| Version | Highlights |
| :--- | :--- |
| **`v0.1.1`** | Cross-process `NamedSharedMemorySlot`, crash-recovering `EngineWorkerPool` (`L1_ENGINE_WORKER_CRASH` + auto-respawn), taint-frozen `RndE3bCuriosity` (RND + Sherman-Morrison `E3B`), `RecurrentRolloutBuffer` (`GAE`), end-to-end `CampaignRLTrainer`, self-supervised `VPT + RayCLIP` prior trainer, and `goldsrc-gym train` / `train-priors` / `eval` CLI. |
| **`v0.1.0`** | Clean-room foundation: `67,136`-byte cache-aligned `QaShmSlot` C11/C++20 & Python `mmap` ABI, localhost JSON-RPC schema/client, 8 deterministic procedural Half-Life skill gyms, `GoldSrcGymEnv` & `GoldSrcVectorEnv`, monotonic taint tracker, Layer-1/2 bug watchdogs, `ddmin` trace bisector, zero-asset issue exporter, taint-gated `Go-Explore` pool, `VPT + RayCLIP` video-prior pipeline, and multi-OS CI preflight gates. |
