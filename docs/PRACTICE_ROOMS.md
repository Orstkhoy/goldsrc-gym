# Practice rooms

The gym contains eight small rooms that need no game files. In the commands and in the code they are called gyms. They are a simple simulation in Python, not real maps: one corridor with one obstacle between the start and the goal.

Their main use is to test the bug rules and to check that training runs at all. They are too easy to show that a bot has learned something.

The rooms and what they stand for in Half-Life:

- `crouch_jump` (jumping into vents): a ledge. Cross it ducked and at least 24 units up.
- `crate_bridge` (`func_pushable`): a pit. Move or press use next to the crate for about a second.
- `button_relay` (`func_button`, `func_door`): a door. Press use near the button, and it stays open.
- `ladder_climb` (`func_ladder`): a ladder shaft. Climb 160 units by walking forward.
- `moving_tram` (`func_tracktrain`): nothing blocks the way. Ride or walk to the goal.
- `breakable_vent` (`func_breakable`): a grate. Attack for two ticks close to it.
- `ally_scanner_escort` (characters that follow): a scanner door. Press use on the ally, then wait for it to arrive.
- `tactical_arena` (combat): one target. Two shots are enough, and it never shoots back.

Limits of the rooms:

- Only the position of the obstacle changes, by up to 12 units.
- The player cannot lose health or die.
- Random input solves most episodes.

## Train and evaluate

```bash
goldsrc-gym train --gym crouch_jump
goldsrc-gym eval ~/.cache/goldsrc-gym/checkpoints/crouch_jump_policy.npz --gym crouch_jump --episodes 10
```

`train` only needs NumPy and takes seconds with the default options. This only shows that training runs. `eval` compares the policy with random actions and with the best single action repeated all the time, on the same episodes. With the default options, the policy beat both in none of the eight rooms.

| Option of `train` | Default | Meaning |
| :--- | :--- | :--- |
| `--gym` | `crouch_jump` | Room to train in |
| `--workers` | `4` | Number of rooms that run together |
| `--iterations` | `8` | Number of training rounds |
| `--steps-per-iter` | `32` | Decisions per room and round |
| `--lr` | `0.015` | Learning rate |
| `--seed` | `2026` | Start value for the random choices |
| `--checkpoint-out` | `checkpoints/<room>_policy.npz` | Policy file to write |
| `--repro-dir` | `repro_bundles` | Where bug reports are written |
| `--video-latents`, `--priors` | none | See [Video priors](VIDEO_PRIORS.md) |

Default paths are inside the [cache folder](INSTALLING.md#where-files-are-kept).

`eval` accepts `--gym` (default `crouch_jump`), `--episodes` (default `4`) and `--seed` (default `2026`).

`train` also accepts `--engine-bin`, `--game-dir` and `--map-stem` for real maps. The engine gives no rewards of its own, so use [`campaign`](TRAINING.md) for that instead.

### How the policy learns

The policy is a small recurrent network that is trained with [PPO](https://arxiv.org/abs/1707.06347). Its training does not look back in time, so it cannot learn tasks that need a long memory. A larger PyTorch network exists in `ppo_lstm_torch.py`, but no trainer uses it.

One decision lasts 4 ticks, which is 0.04 seconds. The reward for each decision is the sum of these parts:

| Part | Weight | Meaning |
| :--- | ---: | :--- |
| Room | 1 | Progress towards the goal, plus 1 for opening the way and 5 for the goal |
| Novelty | 0.25 | 1 for a new place, plus a bonus for unfamiliar views ([RND](https://arxiv.org/abs/1810.12894)) |
| Novelty in this episode | 0.15 | A bonus for views that are new in this episode ([E3B](https://arxiv.org/abs/2210.05805)) |
| Video | 0.5 | Only with [video priors](VIDEO_PRIORS.md) |

A [tainted](ARCHITECTURE.md#taint) run gets no reward at all, and a one-time penalty of 2 when the taint begins.

In the five rooms where something has to be opened, the state right after opening it is saved as a restart point. At the beginning of a training round, each room starts from such a state with a chance of 25 percent, as in [Go-Explore](https://arxiv.org/abs/1901.10995). States that were used less often are preferred. Tainted and finished states are never saved.

## Use the rooms from Python

```python
from goldsrc_gym import GoldSrcVectorEnv

env = GoldSrcVectorEnv(num_envs=8, gym_id="crouch_jump", seed=42)
observations = env.reset()

goals = 0
for _ in range(500):
    actions = env.sample_random_actions()
    observations, rewards, dones, infos = env.step(actions)
    goals += sum(1 for reward in rewards if reward >= 5.0)
env.close()

print(f"Random input reached the goal {goals} times")
```

The interface looks like [Gymnasium](https://gymnasium.farama.org), but it is not the same: `step()` returns four values, and there are no `action_space` and `observation_space`.

## Test the bug rules

`FaultInjectionConfig` switches on artificial faults, so tests can check that each [rule](BUG_HUNTING.md#what-the-bots-notice) raises its alarm:

| Fault | Rule that must notice it |
| :--- | :--- |
| `inject_platform_slip` | `L1_PLATFORM_SLIP` |
| `inject_hull_all_solid` | `L1_HULL_ALL_SOLID` |
| `inject_npc_stuck_teleport` | `L1_NPC_SCRIPT_WARP` |
| `inject_npc_script_timeout` | `L1_NPC_SCRIPT_TIMEOUT` |
| `inject_dead_button` | `L1_UNRESPONSIVE_USE` |
| `inject_emissive_crate_hdr` | `L2_FALSE_EMISSIVE_HDR` |
| `inject_missing_scope_sprite` | `L2_MISSING_SCOPE_HUD` |
| `inject_vanished_dropped_gun` | `L2_PREMATURE_MODEL_LOSS` |

`train` writes a report for every alarm in a room. The recording is shortened with the `ddmin` method, and `replay_bug_bundle(path)` from `goldsrc_gym.envs.bug_replay` plays it again.
