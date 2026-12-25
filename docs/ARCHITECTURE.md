# Architecture

The gym starts many copies of the engine, sends each one the actions of a bot, and reads back what happened. Each copy is a separate process called `gsr_qa_worker`. If one of them crashes, the others go on.

```mermaid
flowchart TD
    E["Engine workers<br>gsr_qa_worker"] <-->|shared memory| P[Worker pool]
    B["Bots<br>script, random, learning"] <-->|actions, observations| P
    P -->|alarms| L["Bug lab<br>replay and shorten"]
    L -->|proven reports| I[Bug inbox]
    C["Control panel"] --> I
    E -.->|read only| C
```

- The **worker pool** starts the engines, keeps them in step, and restarts one that crashed or hangs.
- The **bots** choose the actions. They never see the values that are used to find bugs.
- The **bug lab** [turns an alarm into a report](BUG_HUNTING.md#from-alarm-to-report), or discards it.
- The **control panel** reads the same shared memory and some small files, so it does not slow down a run.

The [practice rooms](PRACTICE_ROOMS.md) use the same memory layout, but replace the engine with a small simulation in Python.

## Layers

The code in `src/goldsrc_gym/` is split into nine layers. A layer may only import the layers in the last column. `tools/preflight.py` checks this.

| Layer | Content | May import |
| :--- | :--- | :--- |
| `types` | Shared data types and flags | nothing |
| `protocol` | [Shared memory and control messages](PROTOCOL.md) | `types` |
| `procedural_gyms` | [Practice rooms](PRACTICE_ROOMS.md) and artificial faults | `types`, `protocol` |
| `oracle` | Bug rules, taint, shortening of recordings, report files | `types`, `protocol` |
| `envs` | Environments, worker pool, bug lab, bug inbox, old bugs of the exam, recordings of the original game | `types`, `protocol`, `procedural_gyms`, `oracle` |
| `video_priors` | [Video priors](VIDEO_PRIORS.md) | `types` |
| `agents` | Bots, training, hunts, exam, comparison with the original game, mail | `types`, `envs`, `oracle`, `video_priors` |
| `panel` | [Control panel](CONTROL_PANEL.md) | `types`, `protocol`, `envs` |
| `cli` | The `goldsrc-gym` command | all of the above |

## Other folders

| Path | Content |
| :--- | :--- |
| `protocol/` | C header and JSON schema of the [protocol](PROTOCOL.md) |
| `tests/` | Tests. They use stand-ins for the engine and need no game files |
| `tools/preflight.py` | All checks that must pass before a push |
| `tools/check_shm_abi.py` | Compares the memory layout in C and Python |
| `tools/bump_version.py` | Changes the version number everywhere |

## Time and repeatability

The engine always runs in fixed steps of 0.01 seconds, no matter how fast the computer is. Every start is a fresh start of the map. The same actions therefore lead to the same result, which is what makes [replays](BUG_HUNTING.md#from-alarm-to-report) possible.

## Taint

A run is tainted when the engine has left the normal rules of the game. What the bot reaches after that may only be possible because of a bug. A bot must not learn from this, or it would learn to use the bug.

These things taint a run:

- the engine teleports a stuck story character
- the engine ends a scripted scene by force
- the player is stuck in solid geometry for 8 ticks
- the player state contains invalid numbers

The first two are only known in the practice rooms, because the engine does not report them yet.

Taint stays when the player enters the next map, because health, weapons and the state of the story also move on. Only a fresh start or a return to a clean saved state removes it.

A tainted run gets no reward, and its states are never used as restart points. The practice-room trainer follows this rule. The rewards in `campaign` and `hunt` do not check taint yet.
