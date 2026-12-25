# Roadmap

This page lists what is planned. The [changelog](../CHANGELOG.md) lists what is done. There are no fixed dates.

## `v0.2.0`: solid work with the real engine

The engine worker, hunting and training on real maps already work. Still open in GoldSrc Reborn:

- Report when the engine secretly helps a stuck story character, and add a switch that turns this help off. The file `world_simulation.cpp` has to be split first, because it is almost at its size limit.
- Save and restore exact states. The save format `GSR_SAVE_V1` leaves out some of them, for example the random spread of shots, the long jump module and a map change that is about to happen.
- Provide pictures, surface kinds, brightness, display checks and the [control messages](PROTOCOL.md#control-messages).

Still open in the gym:

- Run 64 or more engines at the same time.

## `v0.3.0`: trained bots to download

- Build varied practice rooms as real maps for the engine.
- Publish policies that were trained only in these rooms, in the safe `safetensors` format.
- Compare learning with and without [video priors](VIDEO_PRIORS.md) on the maps from `c0a0` to `c2a4`.
- Run faster with [PufferLib](https://github.com/PufferAI/PufferLib).

## `v0.4.0`: compare with other engines

- Add an adapter for Xash3D FWGS and the original Half-Life, so the same recording can be played in several engines and the results compared.

## `v1.0.0`: the whole campaign

- A bot that learns to play the campaign from `c0a0` to `c5a1`, used as a regular test of the engine.
- One command that looks for bugs in a mod.
- A published report about the results.

macOS support returns with GoldSrc Reborn `v1.0.0`.
