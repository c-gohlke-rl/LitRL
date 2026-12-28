from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from lightning.pytorch import Trainer
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.utilities.types import STEP_OUTPUT

from litrl.common import hub_upload
from litrl.common.hub_upload import RunUploader
from litrl.common.huggingface import HuggingfaceCallback
from litrl.schema.callback import CheckpointMode, Metric
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor

FIRST_SCORE = 5.0


class FixedRewardActor(BoringValRewardLoggingActor):
    def __init__(self, val_reward: float) -> None:
        super().__init__()
        self.val_reward = val_reward

    def validation_step(self, batch: Any, batch_idx: int) -> STEP_OUTPUT:
        self.log("val_reward", self.val_reward)
        return BoringModel.validation_step(self, batch, batch_idx)


def fit(val_reward: float, run_dir: Path, max_epochs: int, ckpt_path: str | None = None) -> HuggingfaceCallback:
    callback = HuggingfaceCallback(
        mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD, upload_model=False, local_path=run_dir
    )
    trainer = Trainer(
        callbacks=[callback],
        logger=CSVLogger(run_dir),
        accelerator="cpu",
        max_epochs=max_epochs,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_progress_bar=False,
    )
    trainer.fit(FixedRewardActor(val_reward), ckpt_path=ckpt_path, weights_only=False)
    return callback


@pytest.fixture()
def upload(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stand in for the upload, so that nothing reaches the Hugging Face Hub."""
    fake_upload = MagicMock()
    monkeypatch.setattr(RunUploader, "upload", fake_upload)
    return fake_upload


@pytest.fixture()
def first_checkpoint(tmp_path: Path, upload: MagicMock) -> str:
    checkpoint = fit(FIRST_SCORE, tmp_path.joinpath("first"), max_epochs=1).best_model_path
    upload.reset_mock()
    return checkpoint


def test_resumed_run_that_scores_lower_saves_and_uploads_nothing(
    tmp_path: Path,
    first_checkpoint: str,
    upload: MagicMock,
) -> None:
    resumed_dir = tmp_path.joinpath("resumed")
    resumed = fit(FIRST_SCORE - 1, resumed_dir, max_epochs=2, ckpt_path=first_checkpoint)

    assert resumed.best_model_score == FIRST_SCORE
    assert list(resumed_dir.glob("*.ckpt")) == []
    upload.assert_not_called()


def test_resumed_run_that_scores_higher_uploads_its_own_checkpoint_and_video(
    tmp_path: Path,
    first_checkpoint: str,
    upload: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resumed_dir = tmp_path.joinpath("resumed")
    resumed = fit(FIRST_SCORE + 1, resumed_dir, max_epochs=2, ckpt_path=first_checkpoint)

    (own_checkpoint,) = resumed_dir.glob("*.ckpt")
    assert own_checkpoint.name == "val_reward=6.00__epoch=1__step=2.ckpt"
    upload.assert_called_once_with(str(own_checkpoint), FIRST_SCORE + 1)
    assert Path(first_checkpoint).exists()

    monkeypatch.setattr(hub_upload, "iio", MagicMock())
    resumed.uploader.run.mp4_dir = resumed_dir
    resumed.uploader.staging_dir = resumed_dir
    for epoch in (0, 1):
        resumed_dir.joinpath(f"rl_video-epoch-{epoch:04d}.mp4").touch()
    resumed_dir.joinpath("video.gif").touch()  # stands for the file the mocked conversion writes
    resumed.uploader.add_video(resumed.best_model_path)
    assert resumed.uploader.model_operations[0].path_or_fileobj == str(resumed_dir.joinpath("rl_video-epoch-0001.mp4"))
