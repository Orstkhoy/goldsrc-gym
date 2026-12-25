# Changelog

All notable changes to **`goldsrc-gym`** are documented in this file.

## Unreleased (planned as v0.1.2)

- **Learning in the real engine (`#8`):** `goldsrc-gym campaign` explores real Half-Life maps through `gsr_qa_worker` from `goldsrc-reborn`, rewards new places and maps, and compares the policy with random input and a scripted explorer. Needs PyTorch and your own copy of Half-Life.
- **Control panel (`#8`, `#9`):** `goldsrc-gym panel` shows what every engine sees and does, a floor plan, the learning curve and the bugs found. It can pause or stop a run and is only reachable from your own computer.
- **Bug hunting (`#9`):** `goldsrc-gym hunt` plays every single-player map. An alarm becomes a report only if it repeats in 3 of 3 replays from a fresh start. `goldsrc-gym check-bugs` replays stored bugs on another build, and `goldsrc-gym mail` sends a mail for every new bug right away and a short summary when a hunt ends. The shared memory layout is now version 2, so the matching engine is needed.
- **The exam (`#12`):** `goldsrc-gym exam` puts ten fixed engine bugs back into a private engine build, one at a time, and counts how many the bots find again. A control bug proves that the exam works, and the healthy engine is played too, to count false alarms. First score: 0 of 10.
- **Learning from every hunt:** One bot in `goldsrc-gym hunt` now trains after every map and is saved, so the next hunt starts with everything it knows. The script and random input stay the yardstick, and each hunt says how far everybody got. `--no-learn` switches it off.
- **Judge bugs by mail (`#15`):** While `goldsrc-gym mail replies` runs, a bug mail can be answered with `real`, `false`, `undo` or `status`. Nothing else in a mail is ever followed.
- **Sharper hunting (`#12`):** A player who was stuck for a moment can report a real trap later in the same round, and an earlier harmless alarm no longer hides it from the checks. A round is cut after two minutes, so a map that crawls cannot eat the whole night.
- **GitHub issues from the panel (`#10`):** Bugs a person confirmed can be posted as an issue after a preview of the full text.
- **Sliding on moving platforms:** The bots notice when a player slides on a moving tram, slides because the jump key is held, or is thrown off by a jump. The two jump kinds are one report per map, wherever the tram was at that moment, and the first kind one per place. Needs a `gsr_qa_worker` that measures slides.
- **Honest evaluation (`#7`):** `goldsrc-gym eval` compares a policy with random actions and the best single repeated action on the same episodes.
- **Worker supervision (`#3`):** Engine output is read in the background, so a full pipe is no longer reported as a crash. Workers run in parallel, and failed restarts are retried. `EngineWorkerConfig.headless` and the `map_stem` argument of `EngineWorkerHandle.reset()` are gone.
- **Bug reports that replay (`#4`):** Reports store the right seed and starting state, and `replay_bug_bundle(path)` replays them. Finished states are no longer restart points. The bundle schema is `v2`.
- **Video priors (`#5`):** `ingest-video` and training use the same trained priors. Video files made before this change must be ingested again.
- **Procedural rooms (`#6`):** Every obstacle is visible to the agent. Policies trained before this change should be retrained.
- **Panel on your phone (`#14`):** `goldsrc-gym panel --phone` serves the panel in your home network, only with a secret key. A phone can look, judge bugs, pause and resume.
- **CI (`#2`, `#10`):** Jobs that never got a runner are started again, and macOS is paused until `goldsrc-reborn` `v1.0.0`.

## v0.1.1 — End-to-End Training Foundation, Live Engine Worker Supervisor & VPT/RayCLIP Prior Trainer (2026-12-24)

- **Cross-Process Named Shared-Memory & Crash-Fuzzing Worker Pool (`protocol/shm_named.py`, `envs/worker_pool.py`):**
  - Added `NamedSharedMemorySlot` wrapping OS-backed `multiprocessing.shared_memory.SharedMemory` segments with CPython child `resource_tracker` isolation and fast subprocess-exit detection during lockstep `wait_for_ack`.
  - Added `EngineWorkerPool` and `EngineWorkerHandle` supervising external `goldsrc_reborn --qa-shm --qa-rpc` worker processes (`shell=False`), capturing `ASan`/`UBSan`/segfault crashes into `L1_ENGINE_WORKER_CRASH` `BugFinding` reports with trailing `ActionCmd` ring buffers, and automatically respawning crashed workers mid-run.
- **Taint-Gated Recurrent PPO + `RND`/`E3B` + `Go-Explore` Campaign Trainer (`agents/`):**
  - Added `RndE3bCuriosity` (`agents/rnd_e3b.py`) combining global Random Network Distillation with per-worker $O(d^2)$ Sherman-Morrison Elliptical Episodic Bonuses (`E3B`), frozen cleanly whenever an episode is tainted.
  - Added `RecurrentRolloutBuffer` (`agents/rollout_buffer.py`) with episode-masked Generalized Advantage Estimation (`GAE`) and `CampaignRLTrainer` (`agents/trainer.py`) uniting recurrent Clipped-PPO policy updates, `GoExploreFrontierPool` curriculum resets, optional `VideoProgressPotential` shaping, automated `ddmin` bug repro exports, and safe `allow_pickle=False` `.npz` checkpointing (`evaluate_checkpoint`).
- **Self-Supervised `VPT + RayCLIP` Prior Trainer & Expanded CLI (`video_priors/train_priors.py`, `cli.py`):**
  - Added `fit_video_priors_from_transitions` and `TrainedVideoPriors` fitting 196-D domain-randomized RGB structural descriptors against `64x36` 3D RayGrids via SVD/Ridge alignment alongside Inverse Dynamics weights.
  - Expanded `goldsrc-gym` CLI with `train`, `train-priors`, and `eval` subcommands and optimized macOS CI runner concurrency.

## v0.1.0 — Clean-Room Foundation: Shared-Memory ABI, 8 Procedural Gyms, Taint-Gated Go-Explore, Video Priors & Deterministic Bug Oracle (2026-12-24)

- **Dual-Plane Shared-Memory & JSON-RPC Protocol (`protocol/`, `goldsrc_gym.protocol`):**
  - Authored single-header C11/C++20 `protocol/qa_shm_abi.h` (`GSR_QA_SHM_MAGIC = 0x4753514153484D31`, 64-byte aligned `QaShmSlot` carrying `100 Hz` lockstep `step_ticks`, `UserCmd`, proprioception, monotonic `taint_flags`, Layer-1/Layer-2 watchdog counters, `64x36` 3D RayGrid, and `160x120` offscreen RGB frame) paired with zero-copy `mmap` `ctypes` bindings in `shm_layout.py` and automated compiler `offsetof` verification (`tools/check_shm_abi.py`).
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
