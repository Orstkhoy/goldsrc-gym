# Installing

The practice rooms only need the gym itself. To play real maps, you also need the engine worker and your own copy of Half-Life.

## Install the gym

You need Git and Python 3.11 or newer.

```bash
git clone https://github.com/Orstkhoy/goldsrc-gym.git
cd goldsrc-gym
pip install -e .
goldsrc-gym doctor
```

`doctor` shows your Python version and whether PyTorch is installed. If your system does not allow `pip install`, create a [virtual environment](https://docs.python.org/3/library/venv.html) first.

## Optional packages

The base installation only needs NumPy. Install extras from the same folder:

```bash
pip install -e ".[rl]"
```

| Extra | Installs | Needed for |
| :--- | :--- | :--- |
| `rl` | PyTorch, Gymnasium | `campaign`, `--policy`, and the bot that learns in hunts |
| `video` | PyAV, PyTorch | `ingest-video` |
| `dev` | pytest, Ruff | Working on the gym |
| `puffer` | PufferLib, Gymnasium, PyTorch | Nothing yet |

The gym is not on PyPI. Some of its messages suggest `pip install "goldsrc-gym[rl]"`, which does not work. Use the command above instead.

## Build the engine worker

`gsr_qa_worker` is GoldSrc Reborn without a window and without sound. The normal game cannot be used for hunting or training, and the worker is not part of the GoldSrc Reborn downloads, so you build it yourself.

You need Git, CMake 3.22 or newer and a C++20 compiler, for example Visual Studio 2022 on Windows.

```bash
git clone https://github.com/Orstkhoy/goldsrc-reborn.git
cd goldsrc-reborn
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGSR_ENABLE_VULKAN=OFF -DGSR_BUILD_TESTS=OFF
cmake --build build --config Release --target gsr_qa_worker --parallel
```

With Visual Studio, the program is `build/Release/gsr_qa_worker.exe`. With most other tools, it is `build/gsr_qa_worker`. Pass this path as `--engine-bin`.

The gym and the worker must use the same [memory layout](PROTOCOL.md). If the worker says that the layout version differs, update both projects.

## Point the gym to Half-Life

Pass the folder that contains `valve` as `--game-dir`, for example `steamapps/common/Half-Life` in your Steam library. The gym finds the maps in `valve/maps`. It only reads your game files and never changes them.

## Where files are kept

Unless you choose another path, everything the gym saves is in the cache folder `~/.cache/goldsrc-gym`. `~` is your home folder, also on Windows.

| File or folder | Content |
| :--- | :--- |
| `bugs/` | [Bug reports](BUG_HUNTING.md#files-of-a-report) and the log of discarded alarms |
| `hunter.pt`, `hunter-history.jsonl` | The [bot that learns in hunts](TRAINING.md#the-bot-that-learns-in-hunts) and its results |
| `campaign/` | Policies trained with `campaign`, and alarms raised on the way |
| `compare/` | The report of the [comparison with the original game](COMPARING.md) |
| `exam/` | The private engine copy, reports and results of the [exam](EXAM.md) |
| `maps/` | Floor plans for the control panel |
| `runs/` | The state of running and finished hunts and trainings |
| `phone-key.txt` | The secret key for [phones](CONTROL_PANEL.md#use-the-panel-on-your-phone) |
| `mail.json`, `mail-reply-key.txt`, `mail-replies-seen.json` | [Mail](MAIL.md) settings, without the password |
| `checkpoints/`, `repro_bundles/` | Policies and bug reports from the [practice rooms](PRACTICE_ROOMS.md) |
| `priors/`, `videos/` | Data for the [video priors](VIDEO_PRIORS.md) |
