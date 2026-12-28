from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from litrl.common import hub_upload
from litrl.common.config import ConfigId, get_config
from litrl.model.alphago.model import AlphaGo
from litrl.model.make import make_model
from litrl.train import train

RECORDED_EPISODES = "env.render_each_n_episodes=3"  # leaves validations without a video


def test_run_that_skips_validation_videos_is_published_with_a_video_of_its_best_epoch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = MagicMock()
    api.list_repo_files.return_value = []
    monkeypatch.setattr(hub_upload, "HfApi", MagicMock(return_value=api))
    monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    cfg = get_config(
        ConfigId.SAC_CARTPOLE,
        overrides=[
            RECORDED_EPISODES,
            "trainer.max_epochs=2",
            "trainer.num_sanity_val_steps=0",
            "trainer.limit_train_batches=20",
            "model.cfg.warm_start_steps=300",
            f"trainer.logger.save_dir={tmp_path}",
        ],
    )

    train(cfg)

    published = [operation.path_in_repo for operation in api.create_commit.call_args.kwargs["operations"]]
    assert any(path.endswith(hub_upload.RUN_VIDEO) for path in published)
    assert len(list(tmp_path.glob("*/*/artifacts/videos/rl_video-epoch-*.mp4"))) > 0


def test_alphago_records_a_game_of_its_actor_on_request() -> None:
    model = make_model(get_config(ConfigId.ALPHAGO_CONNECT_FOUR, overrides=[RECORDED_EPISODES]))
    assert isinstance(model, AlphaGo)
    first_opponent = next(iter(model.opponents))

    model.record_validation_video()
    val_env: Any = model.val_env
    val_env.stop_recording()
    videos = [path.name for path in val_env.video_folder.glob("*.mp4")]
    model.teardown("fit")

    assert videos == [f"actor_{first_opponent}-epoch-0.mp4"]
