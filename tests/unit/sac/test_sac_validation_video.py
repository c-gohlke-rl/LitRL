from pathlib import Path
from typing import Any

import pytest

from litrl.common.config import ConfigId, get_config
from litrl.env.env import Env
from litrl.model.make import make_model
from litrl.model.sac.model import Sac

EPOCHS = [1, 3]
VAL_EPISODES = 3
GAME_REWARDS = [1.0, 3.0, 2.0]  # the second game is the best


def test_validation_videos_are_named_after_their_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model(get_config(ConfigId.SAC_CARTPOLE))
    assert isinstance(model, Sac)
    epoch_holder: dict[str, int] = {}
    monkeypatch.setattr(Sac, "current_epoch", property(lambda _: epoch_holder["epoch"]))

    val_env: Any = model.val_env
    for epoch in EPOCHS:
        epoch_holder["epoch"] = epoch
        model.validation_step(batch=None)
    video_folder = Path(val_env.video_folder)
    videos = {path.name for path in video_folder.glob("*.mp4")}
    model.teardown("fit")

    assert not video_folder.exists()
    assert {f"rl_video-epoch-{epoch:04d}.mp4" for epoch in EPOCHS} <= videos


def test_validation_plays_the_configured_episodes_and_records_each(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model(get_config(ConfigId.SAC_CARTPOLE, overrides=[f"model.cfg.val_episodes={VAL_EPISODES}"]))
    assert isinstance(model, Sac)
    episode_rewards: list[float] = []
    env_step = model.val_env.step

    def collect_reward(action: Any) -> Any:
        step = env_step(action)
        if "episode" in step[-1]:
            episode_rewards.append(float(step[-1]["episode"]["r"]))
        return step

    monkeypatch.setattr(model.val_env, "step", collect_reward)
    videos: list[str] = []
    start_recording = Env.start_recording

    def count_recording(self: Env[Any, Any], video_name: str) -> None:
        videos.append(video_name)
        start_recording(self, video_name)

    monkeypatch.setattr(Env, "start_recording", count_recording)

    reward = model.validation_step(batch=None)
    model.teardown("fit")

    assert len(episode_rewards) == VAL_EPISODES
    assert float(reward) == pytest.approx(sum(episode_rewards) / VAL_EPISODES)
    assert len(videos) == VAL_EPISODES


def test_validation_logs_the_reward_of_that_validation_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    model = make_model(get_config(ConfigId.SAC_CARTPOLE, overrides=[f"model.cfg.val_episodes={VAL_EPISODES}"]))
    assert isinstance(model, Sac)
    logged: list[float] = []
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: logged.append(float(args[1])))

    rewards = [float(model.validation_step(batch=None)) for _ in range(3)]
    model.teardown("fit")

    assert logged == rewards


def test_validation_writes_a_video_of_each_game_and_the_best_game_as_the_video_of_the_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = make_model(get_config(ConfigId.SAC_CARTPOLE, overrides=[f"model.cfg.val_episodes={len(GAME_REWARDS)}"]))
    assert isinstance(model, Sac)
    monkeypatch.setattr(Sac, "current_epoch", property(lambda _: 1))
    rewards = iter(GAME_REWARDS)
    play = model._play_validation_episode

    def play_for_a_given_reward(obs: Any, info: Any) -> float:
        play(obs, info)
        return next(rewards)

    monkeypatch.setattr(model, "_play_validation_episode", play_for_a_given_reward)
    val_env: Any = model.val_env

    recording_before_validation = val_env.recording
    model.validation_step(batch=None)
    videos = {path.name: path.read_bytes() for path in Path(val_env.video_folder).glob("*.mp4")}
    model.teardown("fit")

    assert not recording_before_validation
    assert set(videos) == {
        "rl_video-epoch-0001.mp4",
        *(f"rl_video_game_{game:02d}-epoch-0001.mp4" for game in range(3)),
    }
    assert videos["rl_video-epoch-0001.mp4"] == videos["rl_video_game_01-epoch-0001.mp4"]
    assert sorted(videos)[0] == "rl_video-epoch-0001.mp4"  # the upload shows the run with the first video by name
