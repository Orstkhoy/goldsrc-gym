# Bug hunting

`goldsrc-gym hunt` lets bots play the single-player maps in many engines at once. It turns what goes wrong into bug reports that you can replay.

```bash
goldsrc-gym hunt --engine-bin path/to/gsr_qa_worker --game-dir "path/to/Half-Life" --minutes 60
```

You need the [engine worker and Half-Life](INSTALLING.md). Open the [control panel](CONTROL_PANEL.md) to watch the hunt and to judge the reports.

## What happens in a hunt

The hunt goes through all campaign and Hazard Course maps, one map at a time, and starts again from the first map with new random choices. A complete Half-Life installation has 103 of them.

On each map, every engine plays 60 seconds of game time. A round is cut after two minutes of real time, so a slow map cannot use up the whole hunt. When the time is up, the current map is finished first. A map that fails to load is noted, and the hunt goes on.

The engines are shared evenly between these players:

- **Script:** runs forward, turns at walls and presses the use key now and then.
- **Random input:** makes random choices and holds each one for a moment.
- **Curious hands:** explores like the script, but walks up to crates, buttons, wheels and doors. It pulls, pushes, holds and hits them, then moves on.
- **Learning bot:** [learns from every hunt](TRAINING.md#the-bot-that-learns-in-hunts). It needs PyTorch.
- **Trained policy:** only with `--policy`. It plays as it was trained and does not learn further.

## Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--engine-bin` | required | Path to `gsr_qa_worker` |
| `--game-dir` | required | Your Half-Life folder |
| `--minutes` | `60` | How long to hunt |
| `--maps` | all | Map names, separated by commas, for example `c1a0,c1a0a` |
| `--workers` | `16` | Number of engines that run at the same time |
| `--policy` | none | A policy file that plays along |
| `--no-learn` | off | Hunt without the learning bot |
| `--bugs-dir` | `~/.cache/goldsrc-gym/bugs` | Where reports are kept. The panel and mail replies only read the default folder |
| `--seed` | `0` | Start value for the random choices |

## What the bots notice

A rule raises an alarm when a measured value is not allowed. Speeds are in Half-Life units per second. One tick is 0.01 seconds.

| Rule | Alarm |
| :--- | :--- |
| `L1_HULL_ALL_SOLID` | The player is stuck in solid geometry for 8 ticks |
| `L1_PLATFORM_SLIP` | The player slides on a moving platform faster than 40 |
| `L1_PLATFORM_SLIP_JUMP_KEY` | The same, while the jump key is held or was held in the last 32 ticks |
| `L1_PLATFORM_JUMP` | A jump loses more than 40 of the speed of a moving platform |
| `L1_CRATE_STUCK` | A crate does not move, although there is room and the player pushes it for a second or pulls it over 24 units |
| `L1_BROKEN_BUT_THERE` | A broken crate or pane still moves or blocks the way |
| `L1_BROKE_WRONGLY` | Glass breaks that the map marks as unbreakable |
| `L1_DID_NOT_BREAK` | Something breakable takes no damage from five hits |
| `L1_DEAD_BUTTON` | A pressed button gets no answer from any door, lift or train behind it within 1.5 seconds plus the delay of the map, or a wheel turns a quarter of its way without everything that hangs on it |
| `L1_MOVER_STOPPED` | A door, lift or train stands still on its way for 3 seconds, although no player is near |
| `L1_BUTTON_LEFT_BEHIND` | A lift drives off without the button inside it |
| `L1_MAP_LOOP` | The map changes three times within one second |
| `L1_ARMED_AT_START` | A new campaign (`c0a0`) starts with weapons |
| `L1_ENGINE_WORKER_CRASH` | The engine stops, or does not answer within 10 seconds |
| `L1_NAN_OR_INF` | The position or speed of the player is not a valid number |

The three platform rules need a `gsr_qa_worker` that contains [goldsrc-reborn#128](https://github.com/Orstkhoy/goldsrc-reborn/pull/128). The four rules for crates and glass need [goldsrc-reborn#131](https://github.com/Orstkhoy/goldsrc-reborn/pull/131), and the three rules for buttons, doors and lifts need [goldsrc-reborn#158](https://github.com/Orstkhoy/goldsrc-reborn/pull/158). With an older worker, they stay silent.

### Rules that wait for the engine

These rules exist and are tested in the [practice rooms](PRACTICE_ROOMS.md#test-the-bug-rules). They cannot raise an alarm on real maps yet, because `gsr_qa_worker` does not report the values they need.

| Rule | Alarm | Example |
| :--- | :--- | :--- |
| `L1_NPC_SCRIPT_WARP` | The engine teleports a stuck story character after 1.5 seconds | [goldsrc-reborn#38](https://github.com/Orstkhoy/goldsrc-reborn/issues/38) |
| `L1_NPC_SCRIPT_TIMEOUT` | The engine ends a scripted scene by force after 15 seconds | [goldsrc-reborn#38](https://github.com/Orstkhoy/goldsrc-reborn/issues/38) |
| `L1_UNRESPONSIVE_USE` | The use key has no effect 50 times in a row | [goldsrc-reborn#64](https://github.com/Orstkhoy/goldsrc-reborn/issues/64), [goldsrc-reborn#65](https://github.com/Orstkhoy/goldsrc-reborn/issues/65) |
| `L2_FALSE_EMISSIVE_HDR` | A surface that is not a lamp glows brighter than 4.0 | [goldsrc-reborn#109](https://github.com/Orstkhoy/goldsrc-reborn/issues/109) |
| `L2_MISSING_SCOPE_HUD` | The weapon is zoomed, but no scope is drawn | [goldsrc-reborn#110](https://github.com/Orstkhoy/goldsrc-reborn/issues/110) |
| `L2_PREMATURE_MODEL_LOSS` | A dropped weapon or a body disappears too early | [goldsrc-reborn#111](https://github.com/Orstkhoy/goldsrc-reborn/issues/111) |

Rules that start with `L1` check movement, scripts and the engine itself. Rules that start with `L2` check the picture.

## From alarm to report

Every alarm has to pass these steps before you see it:

```mermaid
flowchart TD
    A[Alarm] --> B{"Happens again in<br>3 of 3 replays?"}
    B -- no --> X[Discarded with a reason]
    B -- yes --> C{"Stuck player:<br>does everyone get free?"}
    C -- yes --> X
    C -- no --> D[Shorten the recording]
    D --> E{"Happens again in<br>3 of 3 replays?"}
    E -- no --> X
    E -- yes --> F[Report in the inbox]
```

1. **Replay:** the recording is played three times from a fresh start. The same rule must raise the alarm on the same map and at the same place every time.
2. **Escape test:** this step is only for stuck players. All engines go to the stuck position and try to get free with random input for up to 24 seconds of game time. If everyone gets free, the alarm is discarded.
3. **Shortening:** actions that are not needed are removed or replaced by waiting. This takes at most one minute, so long recordings are not always as short as possible.
4. **Second replay:** the short recording must also work three times out of three.

"The same place" means within 64 units. Platforms move, so `L1_PLATFORM_SLIP` allows 512 units. For the two jump rules and for crashes, the place does not matter.

### Known bugs

An alarm with the same rule on the same map within 128 units of a stored bug counts as the same bug. The three platform rules use the wider distances from above. A known bug is counted as seen again and is not reported twice. If the hunt runs on another engine build and proves the bug again, the report takes the new recording, because the old one may no longer lead to the bug. Your verdict stays.

### Files of a report

Each report is stored as three files:

- `<id>.json` is the complete report with your verdict.
- `<id>.replay` is the recording.
- `<id>.md` is the text for a GitHub issue.

`discarded.log` in the same folder lists every discarded alarm with the reason.

## Watch a recording in the game

The control panel can [start the game for you](CONTROL_PANEL.md#judge-bugs). You can also start it yourself, with GoldSrc Reborn `v0.11.4.2` or newer:

```bash
goldsrc_reborn --base="path/to/Half-Life" --replay=path/to/bug.replay
```

## Check stored bugs on another build

`check-bugs` plays every stored bug three times on the engine build you choose. A bug that no longer happens may be fixed.

```bash
goldsrc-gym check-bugs --engine-bin path/to/gsr_qa_worker --game-dir "path/to/Half-Life"
```

It also accepts `--bugs-dir`. The command ends with exit code 1 if at least one bug did not happen in all three replays.
