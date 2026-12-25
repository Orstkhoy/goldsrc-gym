# GoldSrc Gym — Documentation Hub

Welcome to the central documentation index for **`goldsrc-gym`**. Following our **"One Fact, One File"** policy (see [`../AGENTS.md`](../AGENTS.md)), each architectural decision, wire specification, and milestone lives in a single authoritative file:


## 1. Governance & Contributor Entrypoints

| Document | Purpose |
| :--- | :--- |
| [**`../AGENTS.md`**](../AGENTS.md) | Strict acyclic module DAG, taint-gating scientific contract, `<= 900`-line source cap, zero-asset law, and preflight workflow. |
| [**`../CONTRIBUTING.md`)**](../CONTRIBUTING.md) | Editable install, CLI benchmarks, and PR checklist. |
| [**`../SECURITY.md`**](../SECURITY.md) | IPC loopback boundaries, `allow_pickle=False` deserialization safety, and private vulnerability reporting. |
| [**`../CHANGELOG.md`**](../CHANGELOG.md) | Full per-release changelog from `v0.1.0` onward. |

## 2. Architecture & Milestone Planning

| Document | Purpose |
| :--- | :--- |
| [**`ARCHITECTURE.md`**](ARCHITECTURE.md) | 8-layer acyclic Python/C package DAG, dual-plane Shared-Memory + JSON-RPC harness, and cross-repo integration with `Orstkhoy/goldsrc-reborn` |
| [**`ROADMAP.md`**](ROADMAP.md) | Forward-looking acceptance gates (`v0.1.0` → `v0.2.0` → `v0.3.0` → `v1.0.0`) |


## 3. Formal Subsystem Specifications

| Document | Purpose |
| :--- | :--- |
| [**`specs/SHM_AND_RPC_PROTOCOL.md`**](specs/SHM_AND_RPC_PROTOCOL.md) | Cache-line aligned `67,136`-byte `GsrQaShmSlot` binary layout (`protocol/qa_shm_abi.h`) and localhost JSON-lines control RPC (`protocol/json_rpc_schema.json`) |
| [**`specs/PROCEDURAL_GYMS.md`**](specs/PROCEDURAL_GYMS.md) | 8 zero-asset Half-Life motor, puzzle, escort, and combat pre-training chambers |
| [**`specs/RL_AND_VIDEO_PRIORS.md`**](specs/RL_AND_VIDEO_PRIORS.md) | Recurrent PPO (`LSTM`), `RND`/`E3B` curiosity, taint-gated `Go-Explore` frontier archive, and optional `VPT` Inverse Dynamics + 128-D `VIP`/`RayCLIP` cross-modal video priors |
| [**`specs/BUG_ORACLE_AND_TAINT.md`**](specs/BUG_ORACLE_AND_TAINT.md) | Monotonic taint persistence across `trigger_changelevel`, Layer-1/Layer-2 deterministic watchdogs, Zeller's `ddmin` delta-debugging trace reducer, and zero-asset GitHub Issue bundles |
