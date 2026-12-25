# Bug Oracle, Monotonic Taint & Trace Bisection Specification

> Back to [**Documentation Hub (`docs/README.md`)**](../README.md) · Implementation: [`../../src/goldsrc_gym/oracle/`](../../src/goldsrc_gym/oracle/).

## 1. Monotonic Taint Law (`taint.py`)

In Half-Life, `env_global` flags, player health/HEV, and weapon inventory carry across `trigger_changelevel` + `info_landmark` transitions. Therefore:

- `TaintTracker.update(...)` performs a bitwise OR (`active_taint |= step_taint_flags`).
- `TaintTracker.on_changelevel(new_map)` **preserves `active_taint`** (monotonic persistence across levels).
- Only `TaintTracker.on_cold_reset(map_stem)` or `TaintTracker.on_restore_snapshot(snapshot_taint_flags)` can reset taint back to `snapshot_taint_flags`.

## 2. Two-Layer Deterministic Watchdogs (`watchdogs.py`)

| Layer | Rule ID | Condition Checked | Real Bug Class Caught |
| :---: | :--- | :--- | :--- |
| **Layer 1 (Null & GPU)** | `L1_NPC_SCRIPT_WARP` | `npc_script_stuck_tp_count` increments | `#38` (`c0a0e` stuck Barney `1.5s` warp) |
| **Layer 1 (Null & GPU)** | `L1_NPC_SCRIPT_TIMEOUT` | `npc_script_timeout_count` increments | `#38` (`15.0s` forced script finish) |
| **Layer 1 (Null & GPU)** | `L1_HULL_ALL_SOLID` | `all_solid_ticks >= max_all_solid_ticks` (default `8`) | `trigger_changelevel` / door hull wedging |
| **Layer 1 (Null & GPU)** | `L1_NAN_OR_INF` | `nan_or_inf_events > 0` or non-finite origin/velocity | Physics/shader NaN explosion |
| **Layer 1 (Null & GPU)** | `L1_PLATFORM_SLIP` | `platform_drift_speed_ups > 40.0`, jump key not held | `#37` (`c0a0d` tram carry drift), `#13` (barrier that is still solid after it opened) |
| **Layer 1 (Null & GPU)** | `L1_PLATFORM_SLIP_JUMP_KEY` | The same while the jump key is held, or was held in the last 32 ticks | Tram pushes a player who holds jump to its front |
| **Layer 1 (Null & GPU)** | `L1_PLATFORM_JUMP` | `platform_jump_loss_ups > 40.0` | `v0.8.12` (jumping in the tram throws the player off) |
| **Layer 1 (Null & GPU)** | `L1_UNRESPONSIVE_USE` | `use_attempt_no_effect_streak >= 50` on reachable interactive target | `#64` (`t0a0d` button), `#65` (`c1a0d` HEV) |
| **Layer 2 (Render/HUD)** | `L2_FALSE_EMISSIVE_HDR` | `max_non_lamp_emissive_hdr > 4.0` on wood/crate/concrete class | `#109` (`SandCrt*` glowing white boxes) |
| **Layer 2 (Render/HUD)** | `L2_MISSING_SCOPE_HUD` | `IS_SCOPED` bit active while `hud_scope_quads_drawn == 0` | `#110` (Scout/AWP scope, `sniper_scope.spr`) |
| **Layer 2 (Render/HUD)** | `L2_PREMATURE_MODEL_LOSS` | `unexpected_vanished_weapons > 0` or `premature_culled_corpses > 0` | `#111` (guns/bodies disappearing mid-round) |

## 3. From Alarm to Report (`envs/bug_lab.py`, `envs/bug_store.py`)

An alarm from a real engine is only reported after it passed these steps:

1. **Proof:** the recording is replayed 3 times from a fresh start. The same rule must fire on the same map within 64 units every time. The platform moves, so `L1_PLATFORM_SLIP` may be 512 units apart, and for the two jump rules the place does not matter.
2. **Escape test:** every engine returns to a stuck position. All players try everything for 300 decisions. If everyone gets free, it is thrown away.
3. **Shortening:** unneeded actions are removed, then replaced by waiting where that is enough.
4. **Proof again,** with the short recording.

Reports with the same rule and map within 128 units are one bug. The platform rules use the same wider distances as in step 1. Everything thrown away is logged with its reason in `discarded.log`.

## 4. Delta-Debugging Action Trace Reducer (`trace_bisect.py`)

When an exploration rollout of $500+$ steps triggers a bug, `bisect_action_trace(actions, predicate_fn)` applies Zeller's `ddmin` algorithm to shrink the `ActionCmd` sequence down to a **1-minimal failing subsequence** (often `< 15` commands from the last untainted checkpoint) before `issue_exporter.py` formats a zero-asset Markdown + JSON bug report.
