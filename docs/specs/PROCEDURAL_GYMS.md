# Clean-Room Procedural Skill Gyms Specification

> Back to [**Documentation Hub (`docs/README.md`)**](../README.md) · Implementation: [`../../src/goldsrc_gym/procedural_gyms/`](../../src/goldsrc_gym/procedural_gyms/).

The package ships **eight small clean-room skill rooms** that need no Valve files. They are a quick, deterministic simulation in Python, not real maps: a corridor with one obstacle between the start and the goal. Their main jobs are testing the bug watchdogs and smoke-testing training.

| Gym ID | Obstacle | What clears it | Campaign mechanic it stands for |
| :--- | :--- | :--- | :--- |
| `crouch_jump` | Ledge | Crossing it ducked and at least 24 units up | Crouch-jumping into vents |
| `crate_bridge` | Pit | Moving or using next to the crate for about a second | `func_pushable` |
| `button_relay` | Door | `+use` near the button. The door stays open | `func_button`, `func_door` |
| `ladder_climb` | Ladder shaft | Climbing 160 units while walking forward | `func_ladder` |
| `moving_tram` | None that blocks | Riding or walking to the goal | `func_tracktrain` |
| `breakable_vent` | Grate | Two attack ticks close to it | `func_breakable` |
| `ally_scanner_escort` | Scanner door | `+use` on the ally, then waiting for it to arrive | NPC following and scanners |
| `tactical_arena` | One target | Two shots. It never shoots back | Combat |

## Limits

- Only the obstacle's position varies, by up to 12 units. Sizes, timers, health and enemy counts are fixed.
- The player cannot lose health or die.
- Random input solves nearly every episode, so clearing a room does not show that a policy learned anything. `goldsrc-gym eval` prints the baselines to compare with.
- Varied rooms built as real maps in the engine are planned for `v0.3.0`.

## Synthetic QA Fault Injection Mode

Every procedural chamber supports deterministic **fault injection flags** (`FaultInjectionConfig`) so unit tests and CI can verify that `goldsrc_gym.oracle` reports each of these synthetic faults:
- `inject_platform_slip` (simulates `#37` tram carry drift)
- `inject_npc_stuck_teleport` (simulates `#38` `1.5s` silent NPC warp)
- `inject_dead_button` (simulates `#64` unresponsive `+use` button)
- `inject_emissive_crate_hdr` (simulates `#109` `SandCrt*` white emissive box)
- `inject_missing_scope_sprite` (simulates `#110` `is_scoped` with `0` scope quads)
- `inject_vanished_dropped_gun` (simulates `#111` mid-round weapon disappearance)
