# Protocol

The gym and the engine worker exchange data through shared memory. This page explains the layout. Two files define it exactly, and they must always match:

- [`protocol/qa_shm_abi.h`](../protocol/qa_shm_abi.h) for the engine, in C
- [`shm_layout.py`](../src/goldsrc_gym/protocol/shm_layout.py) for the gym, in Python

Only the worker uses this header. The normal game does not contain it.

Run `python tools/check_shm_abi.py` after every change to one of the two files. `goldsrc-gym verify-abi` checks the Python side of an installed gym.

## One step

Each engine has its own memory segment, called a slot. The gym creates it and passes its name to the worker as `--qa-shm=<name>`. One step works like this:

1. The gym writes the action and increases `req_seq` by one.
2. The worker sees the new number, plays `step_ticks` ticks and writes the results.
3. The worker sets `ack_seq` to the same number. Now the gym may read the results.

If `reset_requested` is 1, the worker starts the map again instead of playing. If `skip_view` is 1, it does not update the depth view, which makes replays faster.

### Place the player

If `reset_requested` is 2, the worker puts the player at `origin_g`, with `velocity_g` and `view_angles_deg`, all three written by the gym. The player is ducked if `button_mask` contains the duck key, and has full health. The world goes on as it is. No tick is played.

A placed player is no fair player any more, so the worker sets `FORCED_NOCLIP_OR_CHEAT` in `taint_flags` until the next reset. Only [the comparison with the original game](COMPARING.md) uses this command. A worker that knows it sets bit 5 of `slot_flags`.

## Memory layout

A slot has 67,136 bytes, which is a multiple of 64. All numbers are little-endian. The current layout version is 2, and a worker with another version refuses to start.

| Bytes | Block | Fields |
| ---: | :--- | :--- |
| 0 to 47 | Header | `magic` (`0x4753514153484D31`), `abi_version`, `slot_flags`, `req_seq`, `ack_seq`, `episode_seed`, `total_sim_ticks` |
| 48 to 95 | Action | `step_ticks`, `fixed_dt`, `forward_move`, `side_move`, `up_move`, `delta_yaw_deg`, `delta_pitch_deg`, `button_mask`, `weapon_select`, `reset_requested`, `strict_scripts`, `skip_view` |
| 96 to 223 | Player | `origin_g`, `velocity_g`, `view_angles_deg`, `health`, `armor`, `active_clip`, `active_reserve`, `active_weapon_id`, `owned_weapons_mask`, `locomotion_flags`, `step_extrinsic_reward`, `damage_dir_rad`, `damage_amount`, `sound_tokens`, `map_stem`, `spatial_cell_hash` |
| 224 to 319 | Bug values | `taint_flags`, `level_transition_count`, `npc_script_stuck_tp_count`, `npc_script_timeout_count`, `all_solid_ticks`, `nan_or_inf_events`, `use_attempt_no_effect_streak`, `platform_drift_speed_ups`, `max_non_lamp_emissive_hdr`, `hud_scope_quads_drawn`, `active_dropped_weapon_models`, `unexpected_vanished_weapons`, `premature_culled_corpses`, `map_crc32`, `interaction_count`, `items_taken_count`, `platform_jump_loss_ups`, `stuck_crate_count`, `broken_but_there_count`, `broke_wrongly_count`, `did_not_break_count`, `dead_button_count`, `stopped_mover_count`, `left_button_count` |
| 320 to 4,927 | Depth view | `ray_depth_q16`, 36 rows of 64 values with 16 bits. 0 to 65,535 means 0 to 4,096 units |
| 4,928 to 7,231 | Kind of object | `ray_mat_entity`, 36 rows of 64 bytes |
| 7,232 to 9,535 | Brightness | `ray_luminance_q8`, 36 rows of 64 bytes |
| 9,536 to 67,135 | Picture | `rgb_160x120`, 120 rows of 160 pixels with 3 bytes each |

The bug values are only for the [bug rules](BUG_HUNTING.md#what-the-bots-notice). Bots must never get them as input.

The low 4 bits of `ray_mat_entity` say what a ray hit: 0 for nothing, 1 for the world, 2 for a door or another object of the map, and 3 for a character. The high 4 bits are meant for the kind of surface.

## What the engine provides today

`gsr_qa_worker` fills in the header, the player state, the depth view and the kind of object. It casts every second ray in both directions and repeats the result, so the real resolution is 32 by 18.

It does not provide these fields yet. They stay 0, except `hud_scope_quads_drawn`, which stays 1:

- **Player:** `step_extrinsic_reward`, `damage_dir_rad`, `sound_tokens`, and the bits for the long jump module and zoomed weapons in `locomotion_flags`
- **Bug values:** `npc_script_stuck_tp_count`, `npc_script_timeout_count`, `use_attempt_no_effect_streak`, `max_non_lamp_emissive_hdr`, `hud_scope_quads_drawn`, `active_dropped_weapon_models`, `unexpected_vanished_weapons`, `premature_culled_corpses`
- **Views:** the kind of surface, brightness and the picture

It also ignores `strict_scripts` and `episode_seed`. The two platform values need [goldsrc-reborn#128](https://github.com/Orstkhoy/goldsrc-reborn/pull/128). The four values for crates and glass need [goldsrc-reborn#131](https://github.com/Orstkhoy/goldsrc-reborn/pull/131). Older workers leave them at 0.

The [practice rooms](PRACTICE_ROOMS.md) use the same layout, but their depth values cover 0 to 1,024 units instead of 0 to 4,096.

## Control messages

A second connection is planned for rare tasks such as loading a map or saving a state. It is not in use: the worker accepts the option `--qa-rpc=127.0.0.1:<port>` and ignores it, and the gym never sends a message.

The format is [JSON-RPC 2.0](https://www.jsonrpc.org/specification) with one message per line, and only on `127.0.0.1`. [`json_rpc_schema.json`](../protocol/json_rpc_schema.json) defines it:

```json
{"jsonrpc": "2.0", "id": 1, "method": "load_map", "params": {"map_stem": "c1a0"}}
```

| Method | Purpose |
| :--- | :--- |
| `ping` | Ask for the engine version and the name of the memory segment |
| `load_map` | Start a map fresh, which also removes [taint](ARCHITECTURE.md#taint) |
| `save_slot`, `restore_slot` | Save an exact state together with its taint, and return to it |
| `set_strict_scripts` | Stop the engine from teleporting stuck story characters, so the real problem shows |
| `export_repro` | Write a bug report |
| `shutdown` | End the worker |
