# Changelog

All notable changes to **`goldsrc-gym`** are documented in this file.

## v0.1.0 — Clean-Room Foundation: Shared-Memory ABI, 8 Procedural Gyms, Taint-Gated Go-Explore, Video Priors & Deterministic Bug Oracle (2026-12-24)

- **Dual-Plane Shared-Memory & JSON-RPC Protocol (`protocol/`, `goldsrc_gym.protocol`):**
  - Authored single-header C11/C++20 `protocol/qa_shm_abi.h` (`GSR_QA_SHM_MAGIC = 0x47535141`, 64-byte aligned `QaShmSlot` carrying `100 Hz` lockstep `step_ticks`, `UserCmd`, proprioception, monotonic `taint_flags`, Layer-1/Layer-2 watchdog counters, `64x36` 3D RayGrid, and `160x120` offscreen RGB frame) paired with zero-copy `mmap` `ctypes` bindings in `shm_layout.py` and automated compiler `offsetof` verification (`tools/check_shm_abi.py`).
  - Added localhost-only JSON-lines control plane schema (`protocol/json_rpc_schema.json`) and client (`rpc_client.py`) for cold lifecycle operations (`ping`, `load_map`, `save_slot`, `restore_slot`, `export_repro`).
- **8 Zero-Asset Clean-Room Procedural Skill Gyms (`goldsrc_gym.procedural_gyms`, `goldsrc_gym.envs`):**
  - Shipped deterministic `100 Hz` clean-room chambers (`crouch_jump`, `crate_bridge`, `button_relay`, `ladder_climb`, `moving_tram`, `breakable_vent`, `ally_scanner_escort`, `tactical_arena`) with domain randomization, synthetic fault-injection hooks for QA verification, single-env `GoldSrcGymEnv`, and batched `GoldSrcVectorEnv`.
- **Taint-Gated RL & Cross-Modal Playthrough Video Priors (`goldsrc_gym.agents`, `goldsrc_gym.video_priors`):**
  - Implemented upstream taint-gated reward combiner (`reward_shaping.py`), novelty-weighted `Go-Explore` frontier savestate pool (`go_explore_pool.py`) that quarantines tainted states, and optional PyTorch Recurrent PPO (`LSTM` + `RND` in `ppo_lstm_torch.py`).
  - Implemented speedrun anomaly filter (`speedrun_filter.py`), 128-D cross-modal `VIP + RayCLIP` RGB-to-RayGrid potential shaping (`vip_rayclip.py`), `VPT` Inverse Dynamics interface (`idm_vpt.py`), and untracked local cache ingestion (`ingest_longplay.py`).
- **Deterministic Two-Layer Bug Oracle & Trace Bisector (`goldsrc_gym.oracle`):**
  - Implemented monotonic `TaintTracker` persisting across `trigger_changelevel` (`taint.py`), Layer-1 physics/script & Layer-2 GPU/HUD invariant watchdogs (`watchdogs.py`), Zeller `ddmin` delta-debugging trace reducer (`trace_bisect.py`), and zero-asset Markdown/JSON GitHub Issue exporter (`issue_exporter.py`).
- **AI-Ready Governance, CLI & Multi-OS CI (`AGENTS.md`, `tools/preflight.py`, `.github/workflows/ci.yml`):**
  - Enforced strict acyclic module import DAG, `<= 900`-line source cap, C/Python ABI lockstep, `allow_pickle=False` safety, and zero-proprietary-asset hygiene via `tools/preflight.py` across Linux, Windows, and macOS CI.
