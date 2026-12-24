"""Regression tests: video latents and the trainer must use the same trained priors."""

from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from goldsrc_gym import GoldSrcGymEnv, GoldSrcVectorEnv
from goldsrc_gym import cli
from goldsrc_gym.agents.trainer import CampaignRLTrainer, TrainerConfig
from goldsrc_gym.video_priors import TrainedVideoPriors, encode_frames_to_cache, load_cached_video_latents


def _fake_av(frames: np.ndarray) -> types.ModuleType:
    """Stands in for PyAV, so the real `ingest-video` command runs without the optional package."""

    class Frame:
        def __init__(self, rgb: np.ndarray) -> None:
            self._rgb = rgb

        def reformat(self, **_: object) -> Frame:
            return self

        def to_ndarray(self) -> np.ndarray:
            return self._rgb

    class Container(contextlib.AbstractContextManager):
        def __exit__(self, *_: object) -> None:
            return None

        def decode(self, video: int) -> list[Frame]:
            return [Frame(f) for f in frames]

    module = types.ModuleType("av")
    module.open = lambda _path: Container()  # type: ignore[attr-defined]
    return module


def _run(*argv: str) -> tuple[int, str]:
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        code = cli.main(list(argv))
    return code, err.getvalue()


class TestVideoPriorsMatch(unittest.TestCase):
    first: pathlib.Path
    second: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.first, cls.second = (pathlib.Path(tmp.name) / f"priors{seed}.npz" for seed in (1, 2))
        for seed, path in ((1, cls.first), (2, cls.second)):
            code, err = _run("train-priors", "--episodes-per-gym", "1", "--out", str(path), "--seed", str(seed))
            assert code == 0, err

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def test_ingested_video_is_comparable_with_what_the_agent_sees(self) -> None:
        env = GoldSrcGymEnv(gym_id="crate_bridge", seed=5, render_rgb=True)
        self.addCleanup(env.close)
        seen = [env.reset(seed=5)[0]]
        for _ in range(7):
            seen.append(env.step(env.sample_random_action())[0])
        (self.dir / "clip.mp4").touch()

        with mock.patch.dict(sys.modules, {"av": _fake_av(np.stack([o.rgb_160x120 for o in seen]))}):
            code, err = _run(
                "ingest-video", str(self.dir / "clip.mp4"), "--stride", "1",
                "--cache-dir", str(self.dir / "cache"), "--priors", str(self.first),
            )
        self.assertEqual(code, 0, err)

        (npz,) = (self.dir / "cache").glob("*.npz")
        bridge = TrainedVideoPriors.load_npz(self.first).to_rayclip_space()
        latents = load_cached_video_latents(npz, bridge=bridge)
        cosines = [float(bridge.encode_raygrid(o) @ z) for o, z in zip(seen, latents)]
        self.assertGreater(min(cosines), 0.7)

    def test_latents_from_other_priors_are_refused(self) -> None:
        frames = np.repeat(np.arange(100, 112, dtype=np.uint8), 60 * 80 * 3).reshape(12, 60, 80, 3)
        bridge = TrainedVideoPriors.load_npz(self.first).to_rayclip_space()
        _, npz = encode_frames_to_cache(frames, clip_label="clip", cache_dir=self.dir, bridge=bridge)
        vec = GoldSrcVectorEnv(num_envs=1)
        self.addCleanup(vec.close)

        CampaignRLTrainer(vec, TrainerConfig(video_latents_npz=npz, priors_npz=self.first))
        with self.assertRaisesRegex(ValueError, "different priors"):
            CampaignRLTrainer(vec, TrainerConfig(video_latents_npz=npz, priors_npz=self.second))
        with self.assertRaisesRegex(ValueError, "needs priors_npz"):
            CampaignRLTrainer(vec, TrainerConfig(video_latents_npz=npz))

    def test_commands_explain_missing_priors(self) -> None:
        (self.dir / "clip.mp4").touch()
        missing = str(self.dir / "none.npz")
        for argv in (
            ["ingest-video", str(self.dir / "clip.mp4"), "--priors", missing],
            ["train", "--video-latents", str(self.dir / "x.npz"), "--priors", missing],
        ):
            code, err = _run(*argv)
            self.assertEqual(code, 1)
            self.assertIn("goldsrc-gym train-priors", err)


if __name__ == "__main__":
    unittest.main()
