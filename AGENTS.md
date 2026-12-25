# Rules for the code

These rules apply to every change in this repository, whether a person or an AI agent makes it. Read them before you change the code. [CONTRIBUTING.md](CONTRIBUTING.md) explains setup and pull requests.

## 1. Documentation

Every fact has one place, and other pages link to it. The [documentation index](docs/README.md) lists all pages. The most important ones for changes are:

- [Architecture](docs/ARCHITECTURE.md): the layers and what each one may import
- [Protocol](docs/PROTOCOL.md): the memory layout that is shared with the engine
- [Bug hunting](docs/BUG_HUNTING.md): the bug rules and the way from alarm to report
- [Roadmap](docs/ROADMAP.md): what is planned
- [Changelog](CHANGELOG.md): what has changed

If a change makes a page wrong, correct the page in the same pull request.

## 2. Structure of the code

1. **Keep the order of the layers.** A layer never imports a layer above it:

   ```text
   types, protocol, procedural_gyms, oracle, envs, video_priors, agents, panel, cli
   ```

   The [table of layers](docs/ARCHITECTURE.md#layers) lists exactly what each one may import.
2. **Keep the core small.** Everything except the optional features must run with only NumPy and the Python standard library. Import `torch`, `gymnasium`, `pufferlib` and `av` only where they are needed, and give a clear message if one is missing.
3. **Keep the memory layout in step.** `protocol/qa_shm_abi.h` and `src/goldsrc_gym/protocol/shm_layout.py` must have the same size, field names and offsets. The engine uses its own copy of the header, so a change also needs a change there.
4. **Keep files short.** A source, header or test file has at most 900 lines. Split a growing file before it reaches the limit.
5. **Load files safely.** Never use `pickle.load`, `pickle.loads` or `allow_pickle=True`. Load PyTorch files with `weights_only=True`.

## 3. Fair learning and repeatable runs

1. **Bots only get what a player could know:** the view, sound, the state of their body, and their own memory. The [bug values](docs/PROTOCOL.md#memory-layout) of the engine belong to the bug rules and must never be an input for a bot.
2. **Taint stays across map changes.** Only a fresh start of a map or a return to a clean saved state may remove it. [Taint](docs/ARCHITECTURE.md#taint) explains why.
3. **Tainted runs teach nothing.** They get no curiosity or video bonus and are never stored as restart points. They go to the bug rules instead. The rewards in `envs/campaign_env.py` do not follow this rule yet.
4. **Runs must be repeatable.** Physics always runs in steps of 0.01 seconds. Use random numbers only with an explicit seed, and never let the clock influence what happens in an environment.

## 4. Game files and media

This repository must stay free of files that belong to others.

- **No game files:** `.bsp`, `.wad`, `.mdl`, `.wav`, `.mp3`, `.spr`, `.pak`, `.pk3`, `.dem`, `.sav`, `.ent`, and no lists of map objects that were exported from the game.
- **No programs:** `.dll`, `.so`, `.dylib`.
- **No pictures or videos:** `.mp4`, `.mkv`, `.webm`, `.avi`, `.mov`, `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tga`.
- **No trained models or data:** `.npz`, `.pt`, `.pth`, `.safetensors`, `.onnx`. They belong in the [local cache folder](docs/INSTALLING.md#where-files-are-kept).
- **Bug reports contain no game files.** They only contain map names, checksums, positions, seeds, recorded actions and measured values.

## 5. Workflow

1. Work on a branch such as `feat/...`, `fix/...` or `docs/...`, with one topic per pull request. Never push directly to `main`.
2. Every bug fix needs a test in `tests/` that fails without the fix. Tests must give the same result every time.
3. macOS is paused until GoldSrc Reborn `v1.0.0`. CI does not test it. Keep the existing macOS code.
4. For the owner's agents: decisions that affect the architecture of both `goldsrc-reborn` and `goldsrc-gym` must also be written down in the private repository `Orstkhoy/goldsrc-reborn-notes`.

### Checks before every push

```bash
python tools/preflight.py
```

This command must pass. It checks:

- the memory layout in C and Python. The C side needs a C compiler and is always checked in CI
- the order of the layers
- that no unsafe `pickle` loading is used
- the limit of 900 lines per file
- that no forbidden file types are in the repository
- that the version number is the same everywhere
- all tests

It cannot check the other rules on this page, for example the rules about learning. Check those yourself.
