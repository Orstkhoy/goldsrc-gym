# AGENTS.md — Authoritative Guide for AI Agents & Contributors

Welcome to **`goldsrc-gym`** — a clean-room, MIT-licensed **Embodied Reinforcement Learning Environment, Cross-Modal Video-Prior Accelerator, and Automated Campaign Bug Oracle** designed for [**`Orstkhoy/goldsrc-reborn`**](https://github.com/Orstkhoy/goldsrc-reborn) (and extensible to Xash3D-FWGS / classic GoldSrc engines).

Read this entire file before proposing architectural changes, adding modules, or opening Pull Requests. Every invariant below is enforced automatically by `python3 tools/preflight.py`.

---

## 1. Documentation Map ("One Fact, One File")

To prevent version and spec drift across Markdown files, keep each class of information in its single authoritative location:

- **Documentation Hub:** [`docs/README.md`](docs/README.md) — central index of architecture guides, wire specifications, and roadmaps.
- **Upcoming Milestones & Scope:** [`docs/ROADMAP.md`](docs/ROADMAP.md) — forward-looking acceptance gates (`v0.1.0` → `v0.2.0` → `v0.3.0` → `v1.0.0`) plus shipped milestone index.
- **Full Release History:** [`CHANGELOG.md`](CHANGELOG.md) — detailed per-release notes (`README.md` carries only the latest release summary).
- **System Architecture & Module DAG:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
- **Subsystem Design Specifications:**
  - [`docs/specs/SHM_AND_RPC_PROTOCOL.md`](docs/specs/SHM_AND_RPC_PROTOCOL.md) — 64-byte aligned `QaShmSlot` binary shared-memory ring + localhost JSON-lines control RPC.
  - [`docs/specs/PROCEDURAL_GYMS.md`](docs/specs/PROCEDURAL_GYMS.md) — 8 zero-asset clean-room Half-Life skill chambers.
  - [`docs/specs/RL_AND_VIDEO_PRIORS.md`](docs/specs/RL_AND_VIDEO_PRIORS.md) — Recurrent PPO, `RND`/`E3B` curiosity, taint-gated `Go-Explore` frontier archive, and optional `VPT` Inverse Dynamics + `VIP`/`RayCLIP` cross-modal video priors.
  - [`docs/specs/BUG_ORACLE_AND_TAINT.md`](docs/specs/BUG_ORACLE_AND_TAINT.md) — Monotonic taint math, Layer-1 (physics/script) & Layer-2 (render/HUD) watchdogs, `ddmin` trace bisection, and zero-asset repro exports.
- **Security Policy:** [`SECURITY.md`](SECURITY.md).

---

## 2. Strict Acyclic Module Dependency Graph (Enforced by `preflight.py`)

```text
goldsrc_gym.types            (pure enums, constants, ActionCmd, Observation, TaintFlags, WatchdogCounters)
   ↑
goldsrc_gym.protocol         (ctypes QaShmSlot lockstep with protocol/qa_shm_abi.h, mmap ring, JSON-RPC client)
   ↑
goldsrc_gym.procedural_gyms  (8 parameterized clean-room Half-Life skill chambers & 100 Hz chamber simulator)
   ↑
goldsrc_gym.oracle           (monotonic taint tracker, Layer-1/2 watchdogs, ddmin trace bisector, issue exporter)
   ↑
goldsrc_gym.envs             (GoldSrcGymEnv single env & vectorized batch runner over procedural or SHM backends)
   ↑
goldsrc_gym.video_priors     (speedrun anomaly filter, 128-D VIP/RayCLIP latent space, VPT IDM, local ingestion)
   ↑
goldsrc_gym.agents           (taint-gated reward combiner, Go-Explore frontier pool, optional PyTorch LSTM-PPO)
   ↑
goldsrc_gym.panel            (local web page that shows what each engine is doing, reads shared memory only)
   ↑
goldsrc_gym.cli              (goldsrc-gym CLI: doctor, list-gyms, verify-abi, bench, train, eval, campaign, hunt, exam, panel and more)
```

### Hard Architectural Rules
1. **Never Invert the DAG:** Lower layers must never import higher layers (e.g., `protocol` must never import `envs` or `agents`; `oracle` must never import `agents` or `video_priors`). `python3 tools/preflight.py` parses the Python AST of every file under `src/goldsrc_gym/` and rejects any upward or cyclic import.
2. **Lightweight Core (`numpy` Only):** Core packages (`types`, `protocol`, `procedural_gyms`, `oracle`, `envs`, `go_explore_pool`, `reward_shaping`) must run with **only `numpy` and the Python 3.11+ standard library** so CI, CLI diagnostics, trace bisection, and procedural gyms run in `< 2 seconds` without heavy GPU wheels. Guard `torch`, `gymnasium`, `pufferlib`, and `av` behind optional imports inside `agents/ppo_lstm_torch.py`, `video_priors/`, or `envs/` adapters.
3. **C/Python Shared-Memory ABI Lockstep:** `protocol/qa_shm_abi.h` and `src/goldsrc_gym/protocol/shm_layout.py` must remain byte-for-byte identical in struct size, field names, and byte offsets. Always run `python3 tools/check_shm_abi.py` (invoked automatically by `tools/preflight.py`) after touching either file.
4. **Source File Line Cap (`<= 900` Lines):** Every source/header/test file (`.py`, `.h`, `.c`, `.cpp`) must remain **`<= 900` lines**. Split growing modules into focused sibling files proactively before hitting the ceiling.

---

## 3. Taint-Gating & Determinism Invariants (Core Scientific Contract)

1. **No Hidden Map-Script Cheating in Policies:** Learning agents (`agents/`) may observe **only** sensory tensors (`64x36` 3D RayGrid, `160x120` RGB, proprioception vitals, and directional audio tokens). Internal engine QA counters (`npc_script_stuck_tp`, `all_solid_ticks`, `max_non_lamp_emissive_hdr`) belong strictly to `oracle/` and must never be fed as policy inputs.
2. **Monotonic Taint Across `trigger_changelevel`:** Once an episode latches any `TaintFlags` bit (e.g., `NPC_SCRIPT_STUCK_TELEPORT` at `1.5s`, `NPC_SCRIPT_TIMEOUT` at `15.0s`, `HULL_ALL_SOLID`, or `NAN_PHYSICS`), `tainted` **must remain `True` across `trigger_changelevel` transitions** (because `env_global` states and inventory carry across maps) and may clear **only** on a cold map boot or restore of an untainted savestate.
3. **Upstream Taint Quarantine:** Tainted steps must receive **zero intrinsic curiosity (`RND`/`E3B`) or video potential (`Phi`) bonus** and must **never** be inserted into the `Go-Explore` savestate frontier pool. Instead, route them directly to `oracle/` for minimal-trace bisection and bug export.
4. **Fixed Lockstep Simulation (`dt = 0.01s`):** Always drive physics at deterministic `100 Hz` (`fixed_dt = 0.01f`, default `frame_skip = 4` -> `25 Hz` agent decisions), seeded explicitly with 64-bit integers. Never introduce wall-clock (`time.time()`) or unseeded global RNG into environment dynamics.

---

## 4. Legal, Copyright & Media Hygiene Rules

- **ZERO Proprietary Valve or Mod Assets in Git:** Never commit `.bsp`, `.wad`, `.mdl`, `.wav`, `.mp3`, `.spr`, `.pak`, `.pk3`, `.dem`, `.sav`, `.ent`, `.dll`, `.so`, `.dylib`, or dumped retail entity JSON graphs.
- **ZERO Playthrough Videos or Extracted Frames in Git:** Never commit `.mp4`, `.mkv`, `.webm`, `.avi`, `.mov`, `.png`, `.jpg`, `.jpeg`, `.bmp`, or `.tga` captures. Video ingestion (`goldsrc-gym ingest-video`) writes compact anonymous `.npz` embeddings exclusively to the user's untracked local cache (`~/.cache/goldsrc-gym/videos/`).
- **Zero-Asset Bug Bundles:** Exported bug reports (`oracle/issue_exporter.py`) contain only map stem names, IEEE `CRC32` checksums, `setpos`/`setang` coordinates, deterministic RNG seeds, compact `UserCmd` input traces, and invariant failure diffs.

---

## 5. Engineering Workflow, Preflight & PR Discipline

1. **Branch & Tight PR Scope:** Branch off `main` (`feat/...`, `fix/...`, `docs/...`), targeting **1 subsystem per PR**. Never push unverified code straight to `main`.
2. **Mandatory Preflight Before Every Push:**
   ```bash
   python3 tools/preflight.py
   ```
   This single command verifies:
   - C/Python `QaShmSlot` byte-offset & struct-size lockstep (`tools/check_shm_abi.py`, including native C compiler `offsetof` verification when `cc`/`gcc`/`clang` is present).
   - Strict acyclic module import DAG across `src/goldsrc_gym/`.
   - `<= 900`-line cap across all tracked `.py`/`.h` files.
   - Zero forbidden proprietary game or media files in the working tree.
   - Version lockstep across `pyproject.toml`, `src/goldsrc_gym/__init__.py`, and `protocol/qa_shm_abi.h`.
   - 100% passing unit & integration test suite (`unittest` / `pytest`).
3. **Every Bugfix Needs a Regression Test:** Add a deterministic test under `tests/test_*.py` that fails without your fix.
4. **macOS is paused until `goldsrc-reborn` `v1.0.0`:** there is no CI job for it, so treat it as untested. Keep existing macOS code in the tree.
5. **For Orstkhoy's Agents:** Cross-repo architectural milestones affecting `Orstkhoy/goldsrc-reborn` and `Orstkhoy/goldsrc-gym` must also be audited and logged in the private `Orstkhoy/goldsrc-reborn-notes` repository.
