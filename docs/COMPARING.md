# Comparing with the original game

`goldsrc-gym compare` repeats what a person did in the original Half-Life and shows where the engine moves the player differently. It finds bugs that no other rule can see, because nobody has to know beforehand what is right.

```bash
goldsrc-gym compare path/to/recordings --engine-bin path/to/gsr_qa_worker --game-dir "path/to/Half-Life"
```

You need the [engine worker and Half-Life](INSTALLING.md), and a recording. The worker must contain the command that [places the player](PROTOCOL.md#place-the-player). An older worker gives a clear message.

## Recordings

A recording is a `.dem` file of the original game. To make one, open the console in Half-Life, type `record myrun`, play, and type `stop`. The file is then in the `valve` folder. Speedrunners also publish their recordings, for example with the runs on [speedrun.com](https://www.speedrun.com/hl1).

A video is not enough, because it does not show which keys were pressed.

Recordings contain game data, so they must [never be added to this repository](../AGENTS.md#4-game-files-and-media). The files are only read. A damaged file is used up to the damage.

## How it works

1. The recording says for every tick where the player was, how fast they moved, where they looked and which keys they pressed.
2. The engine puts its player exactly there and presses the same keys for 8 ticks, about 0.08 seconds.
3. The place where the engine ends is compared with the place in the recording. Then the next 8 ticks start from the recording again, so one difference cannot spoil the rest.
4. The steps are sorted by what the player was doing, for example crouch walking, swimming or falling.

A kind of movement counts as different when at least 25% of its steps differ, at least 50 steps, on at least 3 maps. A step differs when the two places are more than 1 unit and more than 8% of the walked distance apart.

One step that differs proves little. In the recording, a door may have been open or a crate may have stood somewhere else. Therefore:

- Steps on lifts and trains, after damage, in the middle of crouching, inside something solid, or with a jump key that was already held are left out.
- Places where only one of the two players was stopped, or only one had a floor, are listed on their own. Most of them are doors and crates. If there is none, a wall or a floor of the engine is wrong.

## The report

The report is printed and saved in `~/.cache/goldsrc-gym/compare`, as `movement.md` for people and `movement.json` for programs. `--out` sets another folder. Nothing is sent anywhere, and the report contains no local paths.

For each difference, it names an example with a `setpos` command, so you can try it in both games.

## Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `demos` | required | Recordings, or folders with recordings |
| `--engine-bin` | required | Path to `gsr_qa_worker` |
| `--game-dir` | required | Your Half-Life folder |
| `--workers` | `8` | Number of engines that run at the same time |
| `--out` | `~/.cache/goldsrc-gym/compare` | Folder for the report |

## Limits

- It only compares how the player moves. Weapons, monsters and scripts are not compared.
- It uses the tick lengths of the recording. Everywhere else, the gym plays with steps of 0.01 seconds.
- Lifts, trains and crates that move the player are left out, because the recording does not say where they were.
