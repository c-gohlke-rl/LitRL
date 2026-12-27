from pathlib import Path
from typing import Any

import gymnasium as gym
import imageio.v3 as iio
import numpy as np
import numpy.typing as npt
import pytest
from gymnasium.spaces import Discrete

from litrl.env.env import GymEnv

HEIGHT, WIDTH = 33, 45
STRIPE = 3
CODEC_TOLERANCE = 30


def striped_frame() -> npt.NDArray[np.uint8]:
    """Grey stripes of `STRIPE` pixels in both directions: scaling the picture smears their edges."""
    rows, columns = np.indices((HEIGHT, WIDTH)) // STRIPE
    grey = np.where((rows + columns) % 2 == 0, 60, 190).astype(np.uint8)
    return np.repeat(grey[:, :, None], 3, axis=2)


class OddSizedFrames(gym.Env[np.int64, np.int64]):
    metadata = {"render_fps": 10}  # noqa: RUF012
    render_mode = "rgb_array"
    action_space = Discrete(1)
    observation_space = Discrete(1)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.int64, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        return np.int64(0), {}

    def step(self, action: np.int64) -> tuple[np.int64, float, bool, bool, dict[str, Any]]:
        return action, 0.0, False, False, {}

    def render(self) -> npt.NDArray[np.uint8]:
        return striped_frame()


def test_odd_sized_frames_are_padded_not_rescaled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    env = GymEnv(OddSizedFrames(), render_each_n_episodes=1)
    env.reset()
    for _ in range(4):
        env.step(np.int64(0))
    env.stop_recording()
    (video,) = Path(env.video_folder).glob("*.mp4")
    frames = iio.imread(video, plugin="FFMPEG")
    env.close()

    source = striped_frame().astype(int)
    assert frames.shape == (5, HEIGHT + 1, WIDTH + 1, 3)
    decoded = frames[0].astype(int)
    assert np.abs(decoded[:HEIGHT, :WIDTH] - source).max() <= CODEC_TOLERANCE
    assert np.abs(decoded[HEIGHT, :WIDTH] - source[-1]).max() <= CODEC_TOLERANCE
    assert np.abs(decoded[:HEIGHT, WIDTH] - source[:, -1]).max() <= CODEC_TOLERANCE
