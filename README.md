# GoldSrc Gym

[![CI](https://github.com/Orstkhoy/goldsrc-gym/actions/workflows/ci.yml/badge.svg)](https://github.com/Orstkhoy/goldsrc-gym/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

GoldSrc Gym lets bots play the original Half-Life single-player maps to find bugs in the engine. It is made for [GoldSrc Reborn](https://github.com/Orstkhoy/goldsrc-reborn), an open source engine that is compatible with Half-Life.

When a bot notices something wrong, the gym replays the recording from a fresh start. It only reports a bug that happens again in every replay, and a person decides whether the bug is real.

The gym is also a Python environment for reinforcement learning, where a bot learns from rewards by trying things out.

No game files are included. To play real maps, you need your own copy of Half-Life.

## Status

The project is an early alpha.

**What works today**

- Bots play all single-player maps and report bugs, each with a recording that can be replayed.
- They notice five kinds of problems: the player is stuck in a wall, a moving platform pushes or throws the player around, a crate or glass does not do what the map asks for, the engine crashes or freezes, and the player state contains invalid numbers.
- A control panel in the browser shows the bots live and collects the bug reports. It can also be opened on a phone.
- A bot can learn to explore a real map.

**What does not work yet**

- The bots miss most bugs. In the last full exam, they found 0 of 10 old engine bugs that were put back. The checks for moving platforms, crates and glass are newer than that exam.
- One bot learns from every hunt, but it is not proven that this makes it better on real maps.
- The bots explore. They do not fight, solve puzzles or finish the campaign.
- Nothing is drawn, so the bots cannot see wrong textures or a broken display.

The [roadmap](docs/ROADMAP.md) lists what comes next.

## Requirements

- Python 3.11 or newer on Windows or Linux. macOS is paused until GoldSrc Reborn `v1.0.0`.
- For real maps: your own copy of Half-Life and the program `gsr_qa_worker`, which you build from the source code of GoldSrc Reborn.
- For bots that learn on real maps: PyTorch.

[Installing](docs/INSTALLING.md) explains each step.

## Quick start

Install the gym and check that it works. This needs no game files:

```bash
git clone https://github.com/Orstkhoy/goldsrc-gym.git
cd goldsrc-gym
pip install -e .
goldsrc-gym doctor
goldsrc-gym bench
```

With Half-Life and `gsr_qa_worker`, let the bots look for bugs for an hour:

```bash
goldsrc-gym hunt --engine-bin path/to/gsr_qa_worker --game-dir "path/to/Half-Life" --minutes 60
```

Open the control panel in a second terminal to watch them and to judge what they find:

```bash
goldsrc-gym panel
```

The panel can also be [opened on a phone](docs/CONTROL_PANEL.md#use-the-panel-on-your-phone). If the phone cannot reach it, [allow it in Windows Firewall](docs/CONTROL_PANEL.md#allow-the-panel-in-windows-firewall).

## Commands

These commands play real maps and handle the bugs that were found:

| Command | What it does |
| :--- | :--- |
| [`hunt`](docs/BUG_HUNTING.md) | Lets the bots look for bugs |
| [`check-bugs`](docs/BUG_HUNTING.md#check-stored-bugs-on-another-build) | Replays all stored bugs on another engine build |
| [`panel`](docs/CONTROL_PANEL.md) | Opens the control panel |
| [`mail`](docs/MAIL.md) | Sends new bugs by mail and reads your verdicts from replies |
| [`campaign`](docs/TRAINING.md) | Trains a bot to explore one map |
| [`aerzu`](docs/AERZU.md) | Lets the learning bot live in real time and think with a language model |
| [`compare`](docs/COMPARING.md) | Repeats a recording of the original game and shows where the engine moves the player differently |
| [`exam`](docs/EXAM.md) | Counts how many old bugs the bots find again |

These commands need no game files:

| Command | What it does |
| :--- | :--- |
| `doctor` | Shows your Python setup |
| [`list-gyms`](docs/PRACTICE_ROOMS.md) | Lists the eight practice rooms |
| [`train`, `eval`](docs/PRACTICE_ROOMS.md#train-and-evaluate) | Train a small policy in a practice room and compare it with simple players |
| `bench` | Measures how fast the practice rooms run |
| [`train-priors`, `ingest-video`](docs/VIDEO_PRIORS.md) | Experiment with hints from gameplay videos |
| [`verify-abi`](docs/PROTOCOL.md) | Checks the memory layout that is shared with the engine |

`goldsrc-gym <command> --help` lists the options of a command.

## Documentation

- [All documentation pages](docs/README.md)
- [Architecture](docs/ARCHITECTURE.md): how the parts fit together
- [Changelog](CHANGELOG.md): what changed in each version

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request. AI agents also follow [AGENTS.md](AGENTS.md). Please report security problems privately, as described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE). This repository contains no files from Valve, Half-Life, Counter-Strike or any mod.
