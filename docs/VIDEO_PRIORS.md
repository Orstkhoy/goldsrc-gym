# Video priors

This is an experiment. The idea is that a video of a person playing can hint to a bot whether it is making progress. It has only been tried with pictures from the [practice rooms](PRACTICE_ROOMS.md), not with real gameplay videos, and it is not used for real maps.

You need the [`video` extra](INSTALLING.md#optional-packages) for step 2.

## Try it

1. Learn how pictures and depth views belong together. This uses random play in the practice rooms:

   ```bash
   goldsrc-gym train-priors
   ```

2. Turn a video into a list of hints. The whole video is held in memory, so use a short one:

   ```bash
   goldsrc-gym ingest-video path/to/video.mp4
   ```

3. Train with these hints. `ingest-video` prints the path of the file it has written:

   ```bash
   goldsrc-gym train --gym crouch_jump --video-latents path/to/video.npz
   ```

If you run `train-priors` again, you must also ingest your videos again. Files that do not belong together are refused.

## How it works

`train-priors` calculates two projections. One turns a picture of 160 by 120 pixels into 128 numbers, the other does the same with a depth view of 64 by 36 points. Both are chosen so that a picture and a depth view of the same moment give similar numbers. This way, a bot without pictures can be compared with a video. The idea is similar to [VIP](https://arxiv.org/abs/2210.00030).

During training, the bot gets a hint value for each moment. It is the similarity to the most similar video picture, multiplied by a weight that grows from 0.1 at the start of the video to 1.0 at its end. The reward is the change of this value from one decision to the next.

`train-priors` also fits a model that guesses the pressed keys from two pictures in a row, like the first step of [VPT](https://arxiv.org/abs/2206.11795). It is saved, but no trainer uses it yet.

## Which videos are refused

`ingest-video` refuses videos that look like a speedrun, because a bot should learn normal play. It only measures how much the picture changes from one frame to the next. It does not know the map or the time that was needed.

## What is stored

The video itself is never copied. Only the 128 numbers per picture are stored in `~/.cache/goldsrc-gym/videos/`, outside of the repository.

## Options

`train-priors`:

- `--episodes-per-gym` sets how many episodes of random play are used from each room. The default is 2.
- `--out` sets the file to write. The default is `priors/vpt_rayclip_priors.npz` in the [cache folder](INSTALLING.md#where-files-are-kept).
- `--seed` sets the start value for the random choices. The default is 2026.

`ingest-video`:

- `--stride` sets the distance between the pictures that are used. The default is 4, which uses every fourth picture.
- `--cache-dir` sets the folder to write to. The default is `videos/` in the cache folder.

`ingest-video` and `train` both accept `--priors`, the file from `train-priors` to use. Without it, they use the default file.
