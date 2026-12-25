# Training

Two bots can learn on real maps. `goldsrc-gym campaign` trains one on a single map, and one learns a little in every [hunt](BUG_HUNTING.md). Both only learn to explore. They do not fight, solve puzzles or follow the story.

You need the [engine worker, Half-Life and the `rl` extra](INSTALLING.md). To train without game files, see [Practice rooms](PRACTICE_ROOMS.md).

## Train on one map

```bash
goldsrc-gym campaign --engine-bin path/to/gsr_qa_worker --game-dir "path/to/Half-Life" --map-stem c1a0
```

The command does three things:

1. It measures how far random input and a scripted explorer get. Neither of them learns.
2. It trains the bot for a million decisions. You can watch, pause and stop this in the [control panel](CONTROL_PANEL.md).
3. It tests the trained bot and says whether it beats both.

In [one training run on `c1a0`](https://github.com/Orstkhoy/goldsrc-gym/pull/8), the bot visited 261 places per episode, the scripted explorer 181 and random input 86. This was one run on one map, so it does not show how well the bot does elsewhere.

### Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--engine-bin` | required | Path to `gsr_qa_worker` |
| `--game-dir` | required | Your Half-Life folder |
| `--map-stem` | `c1a0` | Map to train on |
| `--steps` | `1000000` | Decisions to train for. `0` only tests the saved policy |
| `--workers` | `16` | Number of engines that run at the same time |
| `--episode-steps` | `750` | Decisions per episode. 750 are 60 seconds of game time |
| `--eval-rounds` | `2` | Test episodes per engine for each player |
| `--policy` | `campaign/<map>.pt` | Policy file to write, inside the [cache folder](INSTALLING.md#where-files-are-kept) by default. It is also read with `--resume` or `--steps 0` |
| `--resume` | off | Continue with the existing policy file |
| `--seed` | `0` | Start value for the random choices |

If the policy file already exists, the old one is kept as `<map>.previous.pt`.

Alarms that are raised during training are saved in `campaign/findings/`. They are not checked by replays. Use `hunt` for reports you can trust.

## What the bot sees and does

The bot decides 12.5 times per second, which is once every 8 game ticks. For each decision it gets:

- a depth view of 32 by 18 points that also marks doors, objects and characters
- a small map of the places around it that it has already visited
- the state of its body, such as speed, health, and whether it stands, ducks or climbs

It then chooses how to walk, turn and look, and which key to press: jump, duck, both, use or attack.

| Event | Reward |
| :--- | ---: |
| Reaching a new place, which is a cube of 64 units | +0.1 |
| Reaching a new map | +3 |
| Dying | -1 |

The policy is a small PyTorch network without a memory of its own. It is trained with [PPO](https://arxiv.org/abs/1707.06347).

## The bot that learns in hunts

One bot learns from every hunt. It gets the same rewards as above, trains after every map and is saved in `~/.cache/goldsrc-gym/hunter.pt`. The next hunt continues with everything it knows.

It plays on about a third of the engines, next to the script and random input. With `--policy`, a fourth player joins, and each one gets about a quarter.

The script and random input never learn, so they are the yardstick. Every hunt ends with a line that compares how many places each player found per round. The results of all hunts are kept in `hunter-history.jsonl`.

**It is not proven yet that this bot gets better on real maps.**

Good to know:

- `--no-learn` hunts without this bot. Without PyTorch, the hunt also runs without it.
- `--policy <file>` lets the bot start from a policy that was trained with `campaign`, but only if it has not learned anything yet.
- If `hunter.pt` cannot be read, it is renamed to `hunter.broken.pt` and learning starts anew.
- To start over, delete `hunter.pt`.
