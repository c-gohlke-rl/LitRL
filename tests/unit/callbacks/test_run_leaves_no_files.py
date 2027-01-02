from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from lightning import Trainer

from litrl.common import hub_upload
from litrl.common.config import ConfigId, get_config
from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.logger import LitRLLogger
from litrl.model.make import make_model
from litrl.model.sac.model import Sac
from litrl.schema.callback import CheckpointMode, Metric

OVERRIDES = ["model.cfg.warm_start_steps=50", "model.cfg.buffer.batch_size=16", "model.cfg.val_episodes=1"]


def test_uploaded_run_only_leaves_files_in_the_mlflow_store(
    tmp_path_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
    committed: dict[str, bool] = {}

    def create_commit(*, operations: list[Any], **_: Any) -> None:
        for operation in operations:
            committed[operation.path_in_repo] = Path(operation.path_or_fileobj).is_file()

    api = MagicMock()
    api.create_commit.side_effect = create_commit
    monkeypatch.setattr(hub_upload, "HfApi", MagicMock(return_value=api))
    save_dir: Path = tmp_path_factory.mktemp("mlruns")
    model: Any = make_model(get_config(ConfigId.SAC_CARTPOLE, overrides=OVERRIDES))
    video_folder: Path = model.val_env.video_folder
    trainer_logger = LitRLLogger(save_dir=str(save_dir))
    trainer = Trainer(
        callbacks=[HuggingfaceCallback(mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD)],
        logger=trainer_logger,
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=5,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )

    trainer.fit(model)

    run_id = str(trainer_logger.run_id)
    hub_run_dir = f"models/CartPole-v1/Sac/v{Sac.hub_version}/{run_id}"
    assert all(committed.values())
    assert {f"{hub_run_dir}/{name}" for name in ("video.mp4", "video.gif", "model.pt")} <= set(committed)
    logged_videos = [artifact.path for artifact in trainer_logger.experiment.list_artifacts(run_id, "videos")]
    assert logged_videos == ["videos/rl_video-epoch-0000.mp4", "videos/rl_video_game_00-epoch-0000.mp4"]
    assert not video_folder.exists()
    assert list(Path.cwd().iterdir()) == []
