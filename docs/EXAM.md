# Exam

The exam answers one question: how many real bugs would the bots notice? It puts ten old, already fixed engine bugs back into a private copy of the engine, one at a time, and lets the bots play the maps where they show.

```bash
goldsrc-gym exam --engine-src path/to/goldsrc-reborn --game-dir "path/to/Half-Life"
```

## Latest result

**The bots found 0 of 10 bugs in the last full exam.** Seven of the ten happened right in front of them, but no rule noticed them. The [first exam](https://github.com/Orstkhoy/goldsrc-gym/pull/12) lists the result for each bug.

The rules for moving platforms, crates and glass were added after that exam. There is no full result with them yet.

## What you need

- Git, CMake and a C++ compiler, because the exam [builds its own engine](INSTALLING.md#build-the-engine-worker)
- A Git clone of GoldSrc Reborn. The exam builds its last commit, so changes you have not committed are left out
- A complete Half-Life installation, including the multiplayer map `rapidcore`

Your engine folder is only read. The private copy, the reports and the results are kept in `~/.cache/goldsrc-gym/exam`. The first build takes some minutes, and later exams reuse it as long as the engine commit and the old bugs stay the same.

## How it works

1. The bots play all exam maps on the healthy engine. Their reports are false alarms, or real bugs of today's engine that are still unknown.
2. They look for a control bug that they must find. If they miss it, the exam itself is broken and the score is marked as not valid.
3. They look for each of the ten old bugs in turn, with the same players and the same random choices as on the healthy engine.

A bug only counts as found if one of the reports is really about it. All of these must be true:

- The old bug happened during the replays.
- The report happens again in 3 of 3 replays with the old bug, and in none without it.
- The healthy engine did not report the same place.

For each missed bug, the exam also says whether it happened in front of the bots or whether they never came across it. Bots do not learn during an exam, so results stay comparable.

## The old bugs

| Bug | Map | What goes wrong |
| :--- | :--- | :--- |
| [#13](https://github.com/Orstkhoy/goldsrc-reborn/issues/13) | `c0a0c` | A barrier swings open, but its collision stays closed |
| [#22](https://github.com/Orstkhoy/goldsrc-reborn/issues/22) | `rapidcore` | Unbreakable glass breaks |
| [#37](https://github.com/Orstkhoy/goldsrc-reborn/issues/37) | `c0a0d` | The moving tram pushes the player to its front |
| [#39](https://github.com/Orstkhoy/goldsrc-reborn/issues/39) | `c0a0` | The campaign starts with all weapons |
| [#46](https://github.com/Orstkhoy/goldsrc-reborn/issues/46) | `t0a0a` | The wheel turns, but the bridge does not |
| [#47](https://github.com/Orstkhoy/goldsrc-reborn/issues/47) | `t0a0b1` | A broken crate can still be pushed around |
| [#63](https://github.com/Orstkhoy/goldsrc-reborn/issues/63) | `t0a0b1` | Crates cannot be pulled, and slide into other objects |
| [#64](https://github.com/Orstkhoy/goldsrc-reborn/issues/64) | `c1a0a` | The lift drives off without its button |
| `v0.8.12 a` | `c0a0` | The game keeps changing back and forth between two maps |
| `v0.8.12 b` | `c0a0` | Jumping in the moving tram throws the player off it |

The numbers are issues of GoldSrc Reborn. The two bugs without a number come from the changelog of its version `v0.8.12`. #46 and #64 come back in a slightly different way or place than in the original report.

Each old bug is a set of exact text changes in [`old_bugs.py`](../src/goldsrc_gym/envs/old_bugs.py). If the engine code has changed at one of these places, the exam stops and names the change that needs an update.

## Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--engine-src` | required | Your clone of GoldSrc Reborn |
| `--game-dir` | required | Your Half-Life folder |
| `--rounds` | `3` | How often each map is played for each bug |
| `--workers` | `16` | Number of engines that run at the same time |
| `--policy` | none | A policy file that plays along, for example `hunter.pt` |
| `--seed` | `0` | Start value for the random choices |

The exit code is 0 if the exam was valid, whatever the score is.
