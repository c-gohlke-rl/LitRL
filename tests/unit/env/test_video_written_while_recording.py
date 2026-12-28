import imageio.v3 as iio

from litrl.env.make import make
from litrl.env.typing import GymId

STEPS = 5


def test_video_is_found_under_its_name_only_once_finished() -> None:
    env = make(GymId.CARTPOLE, val=True)
    env.reset(seed=0, options={"record": True, "epoch": 3})
    for _ in range(STEPS):
        env.step(env.action_space.sample())
    assert not list(env.video_folder.glob("*-epoch-0003.mp4"))

    env.stop_recording()

    (video,) = env.video_folder.iterdir()
    assert video.name == "rl_video-epoch-0003.mp4"
    assert len(iio.imread(video, plugin="FFMPEG")) == STEPS + 1
    env.close()
