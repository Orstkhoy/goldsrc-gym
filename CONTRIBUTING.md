# Contributing

Thank you for helping with GoldSrc Gym. This page explains how to set up the project and send in a change. The rules for the code itself are in [AGENTS.md](AGENTS.md), and they apply to people and AI agents alike.

## Set up

```bash
git clone https://github.com/Orstkhoy/goldsrc-gym.git
cd goldsrc-gym
pip install -e ".[dev]"
```

You do not need Half-Life or the engine to work on most of the code. The tests use stand-ins for the engine. Tests that need PyTorch are skipped without the [`rl` extra](docs/INSTALLING.md#optional-packages).

## Check your change

Run this before every push:

```bash
python tools/preflight.py
```

It checks the [rules that can be checked automatically](AGENTS.md#checks-before-every-push) and runs all tests. To run only one test file while you work:

```bash
python -m unittest discover -s tests -p "test_panel.py"
```

## Open a pull request

1. Create a branch from `main` and name it after its purpose, for example `feat/new-rule`, `fix/panel-crash` or `docs/typo`.
2. Keep the pull request to one topic.
3. Add a test for every bug you fix. It must fail without your fix.
4. Update the documentation and the "Unreleased" part of [CHANGELOG.md](CHANGELOG.md) if users will notice the change.
5. Wait until all checks are green. CI runs on Linux and Windows.

Pull requests are squash merged, and the owner of the project decides about merging.

## Write documentation

- Every fact has one place. Other pages link to it.
- Each topic has one page in [`docs/`](docs/README.md).
- Use short sentences and simple words. Explain a technical term where it first appears.
- Say what works today and what does not.

## Never add game files

Do not commit files from Half-Life, Counter-Strike or a mod, and no pictures or videos of them. The [full rule](AGENTS.md#4-game-files-and-media) lists the file types. Use the [practice rooms](docs/PRACTICE_ROOMS.md) for tests instead.

## Report bugs and security problems

Open an [issue](https://github.com/Orstkhoy/goldsrc-gym/issues) for a bug in the gym. Bugs in the engine belong to [GoldSrc Reborn](https://github.com/Orstkhoy/goldsrc-reborn/issues). Report security problems privately, as described in [SECURITY.md](SECURITY.md).
