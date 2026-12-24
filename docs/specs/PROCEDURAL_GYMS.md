# Clean-Room Procedural Skill Gyms Specification

> Back to [**Documentation Hub (`docs/README.md`)**](../README.md) · Implementation: [`../../src/goldsrc_gym/procedural_gyms/`](../../src/goldsrc_gym/procedural_gyms/).

To ensure `goldsrc-gym` is 100% legal under the MIT License, runnable in CI/Colab with **zero Valve files**, and able to solve cold-start exploration before an agent touches `c0a0`–`c5a1`, the package ships **eight parameterized clean-room Half-Life skill chambers**:

| Gym ID | Core Half-Life Mechanic Taught | Domain-Randomized Parameters | Campaign Chapters Accelerated |
| :--- | :--- | :--- | :--- |
| `crouch_jump` | `Hull 1` (`72u`) → `Hull 3` (`36u`) air-duck ledge & vent entry | Ledge height (`36..54u`), approach run-up, vent depth | `c1a0d`, `c1a1`, `c1a2`, vents across all chapters |
| `crate_bridge` | `func_pushable` `+use` pulling/pushing to bridge floor hazards | Pit width (`64..128u`), crate start offset, friction | `t0a0b`, `c1a1f`, `c1a3`, `c2a4` |
| `button_relay` | Pressing `func_button` & remembering remote timed `func_door` | Corridor distance, door hold timer (`4..12s`), distractor alcoves | `c1a0`, `c2a4e` Blast Pit, `c3a2` Lambda Core |
| `ladder_climb` | Vertical `func_ladder` attachment, look-pitch climb & top dismount | Shaft height (`128..384u`), exit balcony side | `c1a1c`, `c1a4`, `c2a2`, `c2a5` |
| `moving_tram` | Boarding & riding moving `func_tracktrain` without falling off | Platform speed (`80..220u/s`), Lateral turns, stop gate | `c0a0`–`c0a0e`, `c2a2` On A Rail |
| `breakable_vent` | Melee/weapon breaking `func_breakable` grates blocking exits | Grate HP (`15..60`), ammo budget, dark alcove luminance | `c1a0e`, `c1a2`, `c2a3` |
| `ally_scanner_escort` | `+use` recruiting an NPC ally to unlock a retinal scanner door | Escort distance (`160..420u`), doorway choke width | `c0a0e`, `c1a0`, `c1a3`, `c3a2` |
| `tactical_arena` | Cover strafing, wall health/HEV chargers, reload timing & aim | Enemy count (`1..3`), cover pillars, charger reserve | `c1a3` We've Got Hostiles onward |

## Synthetic QA Fault Injection Mode

Every procedural chamber supports deterministic **fault injection flags** (`FaultInjectionConfig`) so unit tests and CI can verify that `goldsrc_gym.oracle` catches real engine regressions with 100% recall and 0% false positives:
- `inject_platform_slip` (simulates `#37` tram carry drift)
- `inject_npc_stuck_teleport` (simulates `#38` `1.5s` silent NPC warp)
- `inject_dead_button` (simulates `#64` unresponsive `+use` button)
- `inject_emissive_crate_hdr` (simulates `#109` `SandCrt*` white emissive box)
- `inject_missing_scope_sprite` (simulates `#110` `is_scoped` with `0` scope quads)
- `inject_vanished_dropped_gun` (simulates `#111` mid-round weapon disappearance)
