# Contributing to GoldSrc Gym

Thanks for contributing to **`goldsrc-gym`**! Please read [**`AGENTS.md`**](AGENTS.md) and browse the [**Documentation Hub (`docs/README.md`)**](docs/README.md) before opening a Pull Request.

## Core Rules

1. **Zero Proprietary Game or Video Media:** Never commit Valve/mod `.bsp`, `.wad`, `.mdl`, `.wav`, `.mp3`, `.spr`, `.pak`, `.dem`, `.sav`, `.ent`, binaries (`.dll`/`.so`/`.dylib`), or playthrough `.mp4`/`.png`/`.jpg` captures. Use our built-in clean-room procedural gyms (`src/goldsrc_gym/procedural_gyms/`) and synthetic tensors in `tests/`.
2. **Acyclic Module Graph:** Respect the strict bottom-up dependency order documented in [`AGENTS.md §2`](AGENTS.md#2-strict-acyclic-module-dependency-graph-enforced-by-preflightpy) (`types` → `protocol` → `procedural_gyms` → `oracle` → `envs` → `video_priors` → `agents` → `cli`).
3. **C/Python Shared-Memory ABI Parity:** Any edit to `protocol/qa_shm_abi.h` or `src/goldsrc_gym/protocol/shm_layout.py` must pass `python3 tools/check_shm_abi.py`.
4. **Modular Source Cap (`<= 900` Lines):** Every `.py` and `.h` file must stay `<= 900` lines.
5. **Lightweight Core:** Keep the base package runnable with `numpy` + Python 3.11+ stdlib only; isolate `torch`, `gymnasium`, `pufferlib`, and `av` imports inside optional adapter modules.

## Local Setup & One-Command Verification

```bash
# Install editable core package
pip install -e .

# Optional: install PyTorch + Gymnasium + video extras
pip install -e ".[rl,video,dev]"

# Run full preflight (ABI check + DAG check + line cap + asset hygiene + test suite)
python3 tools/preflight.py

# Run CLI diagnostics & throughput benchmark on the 8 procedural gyms
goldsrc-gym doctor
goldsrc-gym list-gyms
goldsrc-gym bench --workers 8 --steps 2000
```

## Pull Request Workflow

- Branch off `main` (`feat/<topic>`, `fix/<topic>`, `docs/<topic>`).
- Keep each PR focused on a single subsystem and include deterministic regression tests under `tests/`.
- Ensure `python3 tools/preflight.py` passes locally and all GitHub Actions matrix jobs (**Preflight & C-ABI**, **Linux**, **Windows**, **macOS**) are green before Squash & Merge.
