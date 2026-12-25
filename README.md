# GoldSrc Gym (`goldsrc-gym`)

[![CI](https://github.com/Orstkhoy/goldsrc-gym/actions/workflows/ci.yml/badge.svg)](https://github.com/Orstkhoy/goldsrc-gym/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Engine: GoldSrc Reborn](https://img.shields.io/badge/Engine-GoldSrc%20Reborn-orange.svg)](https://github.com/Orstkhoy/goldsrc-reborn)

**`goldsrc-gym`** is a clean-room, MIT-licensed **Embodied Reinforcement Learning Environment, Cross-Modal Playthrough Video Accelerator, and Automated Campaign Bug Oracle** built for [**GoldSrc Reborn**](https://github.com/Orstkhoy/goldsrc-reborn) (Half-Life 1 & Counter-Strike 1.6).

The goal is an agent that learns to play Half-Life's singleplayer campaign (`c0a0` through `c5a1`) in the real engine and reports the engine bugs it finds, **without shipping any copyrighted Valve or video assets**.

### Status: early alpha

| Part | Today |
| :--- | :--- |
| 8 procedural skill rooms, bug watchdogs, trace reduction, NumPy trainer | Working |
| Learning to explore real campaign maps in `goldsrc-reborn` (`goldsrc-gym campaign`) | First version. Needs the engine's `gsr_qa_worker`, your own copy of Half-Life, and PyTorch |
| Finishing the campaign, fighting, solving puzzles | Not yet. The agent is only rewarded for reaching new places and maps |
| Engine savestates, script fallback counters, HUD and render checks | Not possible yet. The engine does not report them |
| PyTorch LSTM network | Defined, but no trainer uses it yet |
| Video priors | Experimental, only tried on the procedural rooms |

The procedural rooms are simple: random input solves nearly all of them. Use `goldsrc-gym eval` to compare a policy with random input and with the best single repeated action before calling it trained.

> **AI Agents & Contributors:** Read [**`AGENTS.md`**](AGENTS.md) and the [**Documentation Hub (`docs/README.md`)**](docs/README.md) first for module DAG rules, ABI lockstep checks, and preflight invariants.

---

## Architecture Overview

This is the target design. See the status table above for what exists.

```mermaid
flowchart LR
    subgraph Engine["GoldSrc Reborn Workers (100 Hz Lockstep)"]
        W1["SHM Ring (QaShmSlot)"]
        RPC["Localhost JSON-RPC"]
    end

    subgraph Policy["Self-Learning RL & Video Priors"]
        OBS["64x36 RayGrid + 160x120 RGB"]
        RNN["Recurrent PPO (LSTM) + RND/E3B"]
        VID["Optional VPT IDM + VIP/RayCLIP"]
        POOL["Go-Explore Frontier Saves"]
    end

    subgraph Oracle["Upstream Taint Gate & Bug Oracle"]
        GATE{"Monotonic Taint == 0?"}
        BISECT["ddmin Trace Bisector"]
        REPRO["Zero-Asset Bug Bundle"]
    end

    W1 --> OBS
    OBS --> GATE
    GATE -- "Clean (tau = 0)" --> RNN
    VID -. "Telescoping Phi(s)" .-> RNN
    GATE -- "Untainted Milestone" --> POOL
    POOL -- "Restore Frontier" --> RPC
    RNN -- "step_ticks(4, 0.01s)" --> W1
    GATE -- "Tainted / Invariant Fail" --> BISECT
    BISECT --> REPRO
```

### Key Capabilities

- **Zero-Copy Shared-Memory + JSON-RPC Dual Plane (`protocol/qa_shm_abi.h`):** Lockstep atomic ring buffer (`QaShmSlot`) exchanges `UserCmd` actions, `64x36` 3D RayGrid tensors, `160x120` offscreen RGB frames, and QA counters without touching `goldsrc-reborn`'s `engine_ffi.h` or serializing JSON in the hot loop.
- **Taint-Gated `Go-Explore` & Reward Shaping (`goldsrc_gym.agents`):** Prevents RL agents from reward-hacking silent engine fallbacks (such as `1.5s` stuck-NPC warps or `15.0s` script timeouts). Taint latches monotonically across `trigger_changelevel` transitions, zeroing intrinsic bonuses and quarantining tainted trajectories before they enter the frontier savestate pool.
- **8 Built-In Clean-Room Procedural Skill Gyms (`goldsrc_gym.procedural_gyms`):** Train crouch-jumping (`Hull 3`), `func_pushable` crate bridges, delayed button-door relays, ladder climbing, moving trams (`func_tracktrain`), breakable vents, ally scanner escorts, and arena combat immediately after `pip install` — **zero Half-Life files required**.
- **Cross-Modal Playthrough Video Priors (`goldsrc_gym.video_priors`):** Optional OpenAI `VPT`-style Inverse Dynamics action priors paired with a 128-D `VIP + RayCLIP` latent bridge (`RGB <-> 3D RayGrid`) so headless CPU workers benefit from casual human longplay videos while automatically filtering out bunnyhop/boost speedruns.
- **Deterministic Two-Layer Bug Oracle & Delta Debugger (`goldsrc_gym.oracle`):** Layer-1 physics/script watchdogs + Layer-2 GPU/HUD invariant counters (emissive crate spikes, missing scoped HUD quads, premature model culling) paired with Zeller's `ddmin` trace bisector to emit minimal, zero-asset GitHub Issue reproduction bundles.

---

## Quickstart (Runs Out-of-the-Box in 10 Seconds)

```bash
git clone https://github.com/Orstkhoy/goldsrc-gym.git
cd goldsrc-gym
pip install -e .

# Optional: install PyTorch + Gymnasium + video decoding extras
pip install -e ".[rl,video,dev]"

# Verify C/Python SHM ABI, acyclic module DAG, asset hygiene & full test suite
python3 tools/preflight.py

# Inspect environment health, procedural gyms & vectorized throughput
goldsrc-gym doctor
goldsrc-gym list-gyms
goldsrc-gym bench --workers 16 --steps 4000

# Fit cross-modal RayCLIP + VPT priors and train a small recurrent PPO agent (NumPy)
goldsrc-gym train-priors --episodes-per-gym 2
goldsrc-gym train --gym crouch_jump --workers 4 --iterations 8 --steps-per-iter 32

# Compare the result with random input and the best single action
goldsrc-gym eval ~/.cache/goldsrc-gym/checkpoints/crouch_jump_policy.npz --gym crouch_jump --episodes 10
```

### Learning in the Real Engine

Build `gsr_qa_worker` in [`goldsrc-reborn`](https://github.com/Orstkhoy/goldsrc-reborn), then:

```bash
pip install -e ".[rl]"
goldsrc-gym campaign --engine-bin path/to/gsr_qa_worker --game-dir "path/to/Half-Life" --map-stem c1a0
```

While it runs, `goldsrc-gym panel` opens a control panel in your browser. It shows what every engine sees and does, a floor plan, the learning curve and the bugs found, and can pause or stop the training. It is only reachable from your own computer, unless you allow your phone.

This trains for a million decisions, then compares the policy with random input and with a scripted explorer that never learns. Game files are only read from your installation.

### The Panel on Your Phone

```bash
goldsrc-gym panel --phone --mail-link
```

This also serves the panel in your home network and mails you a link with a secret key. Open it on a phone in the same Wi-Fi, once is enough. On the phone you can look, judge bugs, pause and resume. Stopping a run, starting the game and posting issues still need the computer. `--new-key` locks out every phone that had an old link. The connection is not encrypted, so use it only in a network you trust.

Windows Firewall blocks other devices at first. Allow the panel for your own private network once, in a PowerShell window that runs as administrator:

```powershell
New-NetFirewallRule -DisplayName "GoldSrc Gym panel" -Direction Inbound -Protocol TCP -LocalPort 8765 -Profile Private -RemoteAddress LocalSubnet -Action Allow
```

### Finding Engine Bugs

```bash
goldsrc-gym hunt --engine-bin path/to/gsr_qa_worker --game-dir "path/to/Half-Life" --minutes 60
goldsrc-gym panel --game-bin path/to/goldsrc_reborn --game-dir "path/to/Half-Life"
```

The bots play every single-player map in turn. An alarm only becomes a report if it happens again in 3 of 3 replays from a fresh start. Reports are shortened, merged with known ones, and wait in the panel's inbox for your verdict. "Watch in game" plays the recording in the normal game window and then hands you control. Bugs you confirmed can be posted as a GitHub issue with "Create issue", after you have seen the full text. This uses the sign-in of the `gh` program. `goldsrc-gym check-bugs` replays all stored bugs on another engine build.

`goldsrc-gym mail setup you@gmail.com` sends you a mail for every new bug right away, and a short summary when a hunt ends. It asks for a Google app password, which is kept in the Windows Credential Manager. `goldsrc-gym mail off` deletes it again.

**One bot learns from every hunt.** It plays on about a third of the engines, is rewarded for reaching new places, trains after every map, and is saved in `~/.cache/goldsrc-gym/hunter.pt`, so the next hunt starts with everything it knows. The script and random input never learn. They are the yardstick, and every hunt ends with a line that says who got further. This needs PyTorch (`pip install "goldsrc-gym[rl]"`), otherwise the hunt runs without it. `--policy` lets the bot start from a policy you trained with `goldsrc-gym campaign`, and `--no-learn` switches it off.

While `goldsrc-gym mail replies` runs, you can answer such a mail with one word: `real`, `false`, `undo` or `status`. Only replies from your own address with the secret code of the original mail count, and everything else is ignored. The mailbox is opened read-only.

So far the bots notice players stuck in solid geometry, players who slide on moving platforms or are thrown off when they jump, crashes, freezes and invalid numbers. Slides need a `gsr_qa_worker` that measures them.

### The Exam

```bash
goldsrc-gym exam --engine-src path/to/goldsrc-reborn --game-dir "path/to/Half-Life"
```

How many real bugs would the bots notice? The exam puts ten fixed bugs back into a private copy of the engine, one at a time, and lets the bots play the maps where they happened. A bug counts as found only if a proven report is really about it: it must happen again in 3 of 3 replays with the bug and in none without it. The same maps are also played on the healthy engine to count false alarms, and a control bug makes sure that the exam itself works. Your engine folder is only read. The private copy, the reports and the results are kept in `~/.cache/goldsrc-gym/exam`.

### Minimal Python Example

```python
from goldsrc_gym import GoldSrcVectorEnv, GoExploreFrontierPool, TaintGatedRewardShaper

vec_env = GoldSrcVectorEnv(num_envs=8, gym_id="crouch_jump", seed=42)
pool = GoExploreFrontierPool(max_entries=512)
shaper = TaintGatedRewardShaper()

obs = vec_env.reset()
for step in range(250):
    actions = vec_env.sample_random_actions()
    next_obs, ext_rewards, dones, infos = vec_env.step(actions)
    total_rewards = [
        shaper.compute(ext_r, info["novelty"], info["phi_prev"], info["phi_next"], info["tainted"], info["newly_tainted"])
        for ext_r, info in zip(ext_rewards, infos)
    ]
    for i, info in enumerate(infos):
        if info["milestone_reached"]:
            pool.try_archive(cell_key=info["cell_key"], snapshot_bytes=info["snapshot"], tainted=info["tainted"])
```

---

## Latest Release (`v0.1.1`)

- Shipped the full self-learning & worker supervision foundation: cross-process `NamedSharedMemorySlot`, crash-recovering `EngineWorkerPool` (`L1_ENGINE_WORKER_CRASH` capture + auto-respawn), `RndE3bCuriosity` (Random Network Distillation + $O(d^2)$ Sherman-Morrison `E3B`), `CampaignRLTrainer` (Recurrent Clipped-PPO + `GAE` + `Go-Explore` frontier resets + `ddmin` bug export), self-supervised `VPT + RayCLIP` `train-priors`, and `goldsrc-gym train` / `eval` CLI commands. See [**`CHANGELOG.md`**](CHANGELOG.md) for full history.

---

## Repository Map

| Path | Responsibility |
| :--- | :--- |
| [`AGENTS.md`](AGENTS.md) | Authoritative rules for AI agents & human contributors |
| [`docs/`](docs/README.md) | `"One Fact, One File"` architecture, roadmap & formal subsystem specs |
| [`protocol/`](protocol/qa_shm_abi.h) | Single-header C11/C++20 `QaShmSlot` binary ABI & JSON-RPC control schema |
| [`src/goldsrc_gym/`](src/goldsrc_gym/__init__.py) | Acyclic Python SDK (`types` → `protocol` → `procedural_gyms` → `oracle` → `envs` → `video_priors` → `agents` → `panel` → `cli`) |
| [`tools/`](tools/preflight.py) | `preflight.py`, `check_shm_abi.py` (with native C `offsetof` check), and `bump_version.py` |
| [`tests/`](tests/) | Deterministic unit & integration test suites (`unittest` & `pytest` compatible) |

## License

Released under the [**MIT License**](LICENSE). Zero Valve, Half-Life, Counter-Strike, or third-party mod assets are included in or distributed with this repository.
