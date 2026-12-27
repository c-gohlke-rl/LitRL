from pathlib import Path

import imageio.v3 as iio
import pytest

from litrl.env.make import make
from litrl.env.typing import GymId

CONSOLE_FPS = 60
STEPS = 30


def test_breakout_video_plays_in_real_time() -> None:
    pytest.importorskip("ale_py")  # the import registers the Atari environments
    pytest.importorskip("cv2")
    env = make(GymId.BREAKOUT, val=True)
    env.reset(seed=0)
    ale = env.unwrapped.ale
    first_frame = ale.getEpisodeFrameNumber()
    for _ in range(STEPS):
        env.step(0)
    console_frames_per_step = (ale.getEpisodeFrameNumber() - first_frame) / STEPS
    env.stop_recording()
    (video,) = Path(env.video_folder).glob("*.mp4")
    fps = iio.immeta(video, plugin="FFMPEG")["fps"]
    env.close()

    assert fps == pytest.approx(CONSOLE_FPS / console_frames_per_step)
