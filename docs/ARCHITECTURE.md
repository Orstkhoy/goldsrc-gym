# System Architecture

> Back to [**Documentation Hub (`docs/README.md`)**](README.md) · Enforced automatically by `python3 tools/preflight.py`.

`goldsrc-gym` is engineered around two coupled objectives that reinforce rather than compromise each other:

1. **Embodied Self-Learning:** Teach a memory-equipped reinforcement learning policy to clear Half-Life's 85-map campaign (`c0a0`–`c5a1`) from fair sensory inputs (`64x36` 3D RayGrid, `160x120` RGB frames, proprioception, and directional sound tokens) without hardcoded map walkthrough scripts.
2. **Automated Engine Debugging:** Exploit curiosity-driven exploration (`RND` + `Go-Explore`) as an adversarial physics, script, HUD, and RHI fuzzer — using an upstream **Monotonic Taint Gate** so silent engine hacks (`1.5s` stuck-NPC teleports, `15.0s` script timeouts, hull traps) become minimal reproducible bug reports instead of reward-hacked shortcuts.

---

## 1. Strict Acyclic Package DAG

Every module inside `src/goldsrc_gym/` occupies an explicit rank in an acyclic dependency order:

| Rank | Subpackage | Allowed Internal Imports | Responsibility |
| :---: | :--- | :--- | :--- |
| `0` | `goldsrc_gym.types` | *(none)* | Pure dataclasses, bitflags (`ButtonMask`, `LocomotionFlags`, `TaintFlags`), `ActionCmd`, `Observation`, `StepInfo` |
| `1` | `goldsrc_gym.protocol` | `types` | `ctypes` `QaShmSlot` (`67,136` bytes, 64B-aligned), zero-copy `mmap` ring view, localhost JSON-lines `QaRpcClient` |
| `2` | `goldsrc_gym.procedural_gyms` | `types`, `protocol` | 8 parameterized clean-room Half-Life skill gyms + deterministic `100 Hz` chamber simulator & QA fault injector |
| `3` | `goldsrc_gym.oracle` | `types`, `protocol` | Monotonic `TaintTracker`, Layer-1/2 `BugWatchdogSuite`, `ddmin` `bisect_action_trace`, zero-asset `export_issue_bundle` |
| `4` | `goldsrc_gym.envs` | `types`, `protocol`, `procedural_gyms`, `oracle` | `GoldSrcGymEnv` (Gymnasium API compatible) and vectorized `GoldSrcVectorEnv` batch runner |
| `5` | `goldsrc_gym.video_priors` | `types` | Speedrun optical/velocity anomaly filter, 128-D `VIP + RayCLIP` latent bridge, `VPT` IDM interface, local `.npz` cache |
| `6` | `goldsrc_gym.agents` | `types`, `envs`, `oracle`, `video_priors` | `TaintGatedRewardShaper`, `GoExploreFrontierPool`, `RndE3bCuriosity`, `CampaignRLTrainer` (NumPy), checkpoint evaluation against baselines, and a PyTorch LSTM network that is not connected yet |
| `7` | `goldsrc_gym.panel` | `types`, `protocol`, `envs` | Local control panel: shows what each engine sees and does, and can pause or stop a run |
| `8` | `goldsrc_gym.cli` | *all lower ranks* | `goldsrc-gym` CLI (`doctor`, `list-gyms`, `verify-abi`, `bench`, `train`, `train-priors`, `eval`, `ingest-video`, `campaign`, `panel`, `hunt`, `check-bugs`, `mail`) |

---

## 2. Dual-Plane Engine Bridge (Zero `engine_ffi.h` Churn)

> The hot data plane is implemented by `gsr_qa_worker` in `goldsrc-reborn`. The control plane is not implemented yet.

To avoid coupling RL research iterations to `Orstkhoy/goldsrc-reborn`'s Windows Rust launcher C-ABI (`engine_ffi.h`), `goldsrc-gym` communicates with `gsr_qa_worker` processes across two planes:

- **Hot Data Plane (`--qa-shm=<segment_name>`):** A fixed `67,136`-byte cache-aligned shared-memory slot (`protocol/qa_shm_abi.h`) synchronized via `req_seq` / `ack_seq` sequence counters. Delivers zero-allocation `step_ticks(4, 0.01f)` ticks and zero-copy `numpy.ndarray` views over the `64x36` RayGrid and `160x120` RGB buffer.
- **Cold Control Plane (`--qa-rpc=127.0.0.1:<port>`):** Newline-delimited JSON-RPC (`protocol/json_rpc_schema.json`) used strictly for infrequent episode lifecycle operations (`ping`, `load_map`, `save_slot`, `restore_slot`, `set_strict_scripts`, `export_repro`).

---

## 3. Upstream Taint Quarantine Pipeline

On every environment step:

1. Worker advances `N` fixed `100 Hz` physics ticks (`dt = 0.01s`) on the real player entity.
2. `TaintTracker` inspects the oracle block (`taint_flags`, `npc_script_stuck_tp_count`, `npc_script_timeout_count`, `all_solid_ticks`, `nan_or_inf_events`). Once latched, `tainted` stays `True` even across `trigger_changelevel` transitions.
3. `BugWatchdogSuite` evaluates deterministic Layer-1 (physics/script/platform/button) and Layer-2 (non-lamp HDR emissive spikes, missing scoped HUD quads, vanished dropped weapons) invariants.
4. If clean (`tainted == False`), `TaintGatedRewardShaper` awards extrinsic + `RND`/`E3B` curiosity + optional `VIP` video potential `gamma * Phi(s') - Phi(s)`, and `GoExploreFrontierPool` archives novel spatial/trigger milestones.
5. If newly tainted or a watchdog fires, intrinsic rewards are zeroed, frontier archiving is blocked, and `oracle/` bisects the trailing `UserCmd` trace into a minimal bug bundle.
