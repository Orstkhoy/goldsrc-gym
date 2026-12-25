# Shared-Memory & JSON-RPC Wire Protocol Specification

> Back to [**Documentation Hub (`docs/README.md`)**](../README.md) · Authoritative C header: [`../../protocol/qa_shm_abi.h`](../../protocol/qa_shm_abi.h) · Python binding: [`../../src/goldsrc_gym/protocol/shm_layout.py`](../../src/goldsrc_gym/protocol/shm_layout.py).

> **Status:** `gsr_qa_worker` in `goldsrc-reborn` implements the shared memory part. It does not provide surface classes, luminance, RGB frames, script fallback counters, platform drift, HUD counters or the control RPC yet. Those fields stay zero, except `hud_scope_quads_drawn`, which stays 1.
>
> The low nibble of `ray_mat_entity` is 0 for nothing, 1 for the world, 2 for a brush entity and 3 for a character. The procedural rooms scale `ray_depth_q16` to `0..1024` units instead of the `0..4096` specified here.

## 1. Design Goals

1. **Zero JSON Overhead in the `100 Hz` Loop:** All per-step inputs (`UserCmd`, `step_ticks`) and outputs (proprioception, taint/watchdog counters, `64x36` 3D RayGrid, `160x120` RGB frame) live in a single fixed-size **`67,136`-byte** (`1,049 x 64B` cache lines) little-endian memory-mapped struct (`GsrQaShmSlot`).
2. **Zero Implicit Padding:** Every field offset is naturally aligned, every major block boundary (`0`, `48`, `96`, `224`, `320`, `4928`, `7232`, `9536`, `67136`) is explicitly padded and verified via `static_assert` in C11/C++20 and `python3 tools/check_shm_abi.py` in CI.
3. **Zero `engine_ffi.h` Coupling:** only the separate `gsr_qa_worker` program in `goldsrc-reborn` uses `qa_shm_abi.h`. The game and `goldsrc_launcher.exe` stay untouched.

## 2. `GsrQaShmSlot` Memory Map (`67,136` Bytes Total)

| Byte Range | Size | Block | Key Fields |
| :--- | ---: | :--- | :--- |
| `0 .. 47` | `48 B` | **Header & Sync** | `magic` (`0x4753514153484D31`), `abi_version` (`2`), `slot_flags`, `req_seq`, `ack_seq`, `episode_seed`, `total_sim_ticks` |
| `48 .. 95` | `48 B` | **Action Command** | `step_ticks` (default `4`), `fixed_dt` (`0.01f`), `forward_move`, `side_move`, `up_move`, `delta_yaw_deg`, `delta_pitch_deg`, `button_mask`, `weapon_select`, `reset_requested`, `strict_scripts`, `skip_view` |
| `96 .. 223` | `128 B` | **Proprioception** | `origin_g[3]`, `velocity_g[3]`, `view_angles_deg[2]`, `health`, `armor`, `active_clip`, `active_reserve`, `active_weapon_id`, `owned_weapons_mask`, `locomotion_flags`, `step_extrinsic_reward`, `damage_dir_rad`, `damage_amount`, `sound_tokens[4]`, `map_stem[32]`, `spatial_cell_hash` |
| `224 .. 319` | `96 B` | **Oracle & Taint** *(Hidden from policy)* | `taint_flags`, `level_transition_count`, `npc_script_stuck_tp_count`, `npc_script_timeout_count`, `all_solid_ticks`, `nan_or_inf_events`, `use_attempt_no_effect_streak`, `platform_drift_speed_ups`, `max_non_lamp_emissive_hdr`, `hud_scope_quads_drawn`, `active_dropped_weapon_models`, `unexpected_vanished_weapons`, `premature_culled_corpses`, `map_crc32`, `interaction_count`, `items_taken_count`, `platform_jump_loss_ups` |
| `320 .. 4927` | `4,608 B` | **RayGrid Depth** | `uint16_t ray_depth_q16[36][64]` (`0..65535` mapped to `0..4096` GoldSrc units) |
| `4928 .. 7231` | `2,304 B` | **RayGrid Material/Entity** | `uint8_t ray_mat_entity[36][64]` (high nibble: PBR surface class; low nibble: hit entity category) |
| `7232 .. 9535` | `2,304 B` | **RayGrid Luminance** | `uint8_t ray_luminance_q8[36][64]` (quantized surface radiance `0..255`) |
| `9536 .. 67135` | `57,600 B` | **Offscreen RGB** | `uint8_t rgb_160x120[120][160][3]` (`sRGB` top-to-bottom row-major) |

## 3. Lockstep Sequence Handshake

1. Trainer writes the **Action Command** fields (`48..95`) and increments `req_seq` (`req_seq = ack_seq + 1` with release semantics).
2. Engine worker observes `req_seq > ack_seq`, executes `step_ticks` deterministic ticks of `fixed_dt = 0.01f` on `step_player`, populates **Proprioception**, **Oracle & Taint**, and **Sensory Tensor** blocks, and stores `ack_seq = req_seq` with release semantics.

## 4. Cold Control Plane (`protocol/json_rpc_schema.json`)

Bound strictly to `127.0.0.1` over TCP newline-delimited JSON (`{"id": 1, "method": "...", "params": {...}}\n`):
- `ping` → returns engine version, RHI backend, and active SHM segment name.
- `load_map` → cold-boots `<map_stem>.bsp` (only operation besides untainted `restore_slot` permitted to clear `taint_flags`).
- `save_slot` / `restore_slot` → serializes or restores a bit-exact `GSR_SAVE_V1` state snapshot together with its `taint_flags` watermark.
- `set_strict_scripts` → toggles `sv_strict_scripts 0/1` (`1` disables silent `1.5s` stuck-NPC warps so softlocks surface directly).
