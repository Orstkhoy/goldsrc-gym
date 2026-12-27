# Changelog

This file lists the changes in each version of GoldSrc Gym.

## Unreleased

Planned as `v0.1.2`.

### Added

**Bug hunting**

- `goldsrc-gym hunt` lets bots play all single-player maps. An alarm only becomes a report if it happens again in 3 of 3 replays from a fresh start. ([#9])
- `goldsrc-gym check-bugs` replays all stored bugs on another engine build. ([#9])
- The bots notice when a moving platform makes the player slide, or when a jump on it throws the player off. This needs a `gsr_qa_worker` that measures slides. ([#17])
- The bots notice crates that cannot be moved, broken things that are still there, unbreakable glass that breaks, and breakable things that do not break. This needs a `gsr_qa_worker` that measures it. ([#18])
- The bots notice buttons and wheels that work while nothing behind them moves, doors, lifts and trains that stop on their way, and lifts that drive off without their button. This needs a `gsr_qa_worker` that measures it. ([#23])
- The bots notice when the game keeps changing between two maps, and when a new campaign starts with weapons. ([#25])
- A new kind of player walks up to crates, buttons, wheels and doors and pulls, pushes, holds and hits them. ([#26])
- `goldsrc-gym compare` repeats what a person did in the original game and shows which kinds of movement the engine gets wrong. It needs a recording and a `gsr_qa_worker` that can place the player. ([#20])
- `goldsrc-gym exam` puts ten old engine bugs back into a private engine copy and counts how many the bots find again. The first score is 0 of 10. The old bugs fit the code of GoldSrc Reborn `v0.11.4.4`. ([#12], [#22], [#27])

**Learning**

- `goldsrc-gym campaign` trains a bot to explore a real map and compares it with random input and a scripted explorer. It needs PyTorch and your own copy of Half-Life. ([#8])
- One bot learns from every hunt and is saved, so the next hunt continues with what it knows. `--no-learn` switches this off. ([#16])
- `goldsrc-gym aerzu` lets the learning bot live in real time with a language model inside. The inner state of the model is a sense of his network at every decision, and he can write you letters. It needs llama.cpp and a model on your computer. ([#21])
- `goldsrc-gym eval` compares a policy with random actions and with the best single repeated action. ([#7])

**Control panel and mail**

- `goldsrc-gym panel` shows what every engine sees and does, a floor plan, the learning progress and the bugs that were found. It can pause or stop a run. ([#8], [#9])
- The panel has a tab that shows what Ärzu sees, thinks and wants. You can also talk to him there. ([#21])
- **Teach him** in the panel opens GoldSrc Reborn on the map where he needs help and records you. Ärzu remembers the way you went and tries it at once. ([#21])
- Bugs that a person confirmed can be posted as a GitHub issue after a preview. ([#10])
- `goldsrc-gym panel --phone` opens the panel for phones in the home network that have a secret key. ([#14])
- `goldsrc-gym mail` sends a mail for every new bug and a summary when a hunt ends. ([#9], [#13])
- While `goldsrc-gym mail replies` runs, a bug mail can be answered with `real`, `false`, `undo` or `status`. ([#15])

**Other**

- `replay_bug_bundle(path)` replays a bug report from a practice room. ([#4])
- CI jobs that never got a runner are started again. ([#2])

### Changed

- The shared memory layout is now version 2, so the gym and the engine worker must both be up to date. ([#9])
- Engine workers run in parallel, and a failed restart is tried again. ([#3])
- Bug reports from the practice rooms use the format `goldsrc-gym.bug-bundle.v2`. ([#4])
- macOS is paused until GoldSrc Reborn `v1.0.0`. ([#10])
- The documentation has one page for each topic. ([#19])

### Removed

- `EngineWorkerConfig.headless` and the `map_stem` argument of `EngineWorkerHandle.reset()`. ([#3])

### Fixed

- An engine that writes a lot of text is no longer reported as crashed. ([#3])
- Bug reports store the right seed and starting state. ([#4])
- Finished states are no longer used as restart points. ([#4])
- `ingest-video` and training use the same trained priors. Videos that were ingested before must be ingested again. ([#5])
- Every obstacle in the practice rooms is visible to the bot. Policies that were trained before should be trained again. ([#6])
- A player who was stuck for a moment can still report a real trap later in the same round. ([#12])
- An earlier harmless alarm no longer hides a real one from the checks. ([#12])
- A round is cut after two minutes, so a slow map cannot use up a whole hunt. ([#12])
- A known bug is no longer announced as new when the first alarm was a bit away from its stored place. ([#24])
- A known bug that is proven again on another engine build takes the new recording. ([#24])

## v0.1.1 (2026-12-24)

Training from start to end, and supervised engine workers. ([#1])

### Added

- `NamedSharedMemorySlot` shares a memory slot between processes and quickly notices when a worker has stopped.
- `EngineWorkerPool` and `EngineWorkerHandle` start engine workers and restart them after a crash. A crash is reported as `L1_ENGINE_WORKER_CRASH` with the last actions.
- `RndE3bCuriosity` gives a bonus for unfamiliar views, using RND and E3B. It stands still while a run is tainted.
- `CampaignRLTrainer` trains a small recurrent policy with PPO. It uses restart points, optional video hints and `RecurrentRolloutBuffer`, writes shortened bug reports and saves policies as `.npz` files.
- `evaluate_checkpoint` tests a saved policy.
- `fit_video_priors_from_transitions` and `TrainedVideoPriors` learn how pictures and depth views belong together, and guess actions from pictures.
- The commands `train`, `train-priors` and `eval`.

### Changed

- CI tests macOS with one Python version instead of two.

## v0.1.0 (2026-12-24)

The first version.

### Added

- **Protocol:** the shared memory layout in `protocol/qa_shm_abi.h` with its Python counterpart `shm_layout.py`, and `tools/check_shm_abi.py` to compare them. A JSON-RPC schema and a client for control messages, only on the local computer.
- **Practice rooms:** eight rooms that need no game files, with random obstacle positions and artificial faults for tests. `GoldSrcGymEnv` runs one room and `GoldSrcVectorEnv` runs several.
- **Learning:** a reward that ignores tainted runs (`reward_shaping.py`), a pool of restart points (`go_explore_pool.py`), and an optional PyTorch network with memory (`ppo_lstm_torch.py`).
- **Video priors:** a filter for speedruns (`speedrun_filter.py`), 128 numbers that make pictures and depth views comparable (`vip_rayclip.py`), a model that guesses actions from pictures (`idm_vpt.py`), and a local store for ingested videos (`ingest_longplay.py`).
- **Bug rules:** taint that stays across map changes (`taint.py`), rules for movement, scripts and the picture (`watchdogs.py`), shortening of recordings with `ddmin` (`trace_bisect.py`), and bug reports without game files (`issue_exporter.py`).
- **Project rules:** `AGENTS.md`, and `tools/preflight.py` to check the order of the layers, a limit of 900 lines per file, the memory layout, safe loading of files, and that no game files are added. CI runs on Linux, Windows and macOS.

[#1]: https://github.com/Orstkhoy/goldsrc-gym/pull/1
[#2]: https://github.com/Orstkhoy/goldsrc-gym/pull/2
[#3]: https://github.com/Orstkhoy/goldsrc-gym/pull/3
[#4]: https://github.com/Orstkhoy/goldsrc-gym/pull/4
[#5]: https://github.com/Orstkhoy/goldsrc-gym/pull/5
[#6]: https://github.com/Orstkhoy/goldsrc-gym/pull/6
[#7]: https://github.com/Orstkhoy/goldsrc-gym/pull/7
[#8]: https://github.com/Orstkhoy/goldsrc-gym/pull/8
[#9]: https://github.com/Orstkhoy/goldsrc-gym/pull/9
[#10]: https://github.com/Orstkhoy/goldsrc-gym/pull/10
[#12]: https://github.com/Orstkhoy/goldsrc-gym/pull/12
[#13]: https://github.com/Orstkhoy/goldsrc-gym/pull/13
[#14]: https://github.com/Orstkhoy/goldsrc-gym/pull/14
[#15]: https://github.com/Orstkhoy/goldsrc-gym/pull/15
[#16]: https://github.com/Orstkhoy/goldsrc-gym/pull/16
[#17]: https://github.com/Orstkhoy/goldsrc-gym/pull/17
[#18]: https://github.com/Orstkhoy/goldsrc-gym/pull/18
[#19]: https://github.com/Orstkhoy/goldsrc-gym/pull/19
[#20]: https://github.com/Orstkhoy/goldsrc-gym/pull/20
[#21]: https://github.com/Orstkhoy/goldsrc-gym/pull/21
[#22]: https://github.com/Orstkhoy/goldsrc-gym/pull/22
[#23]: https://github.com/Orstkhoy/goldsrc-gym/pull/23
[#24]: https://github.com/Orstkhoy/goldsrc-gym/pull/24
[#25]: https://github.com/Orstkhoy/goldsrc-gym/pull/25
[#26]: https://github.com/Orstkhoy/goldsrc-gym/pull/26
[#27]: https://github.com/Orstkhoy/goldsrc-gym/pull/27
