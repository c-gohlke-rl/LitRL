from pathlib import Path
from unittest.mock import MagicMock

import pytest
from huggingface_hub import HfApi
from lightning.pytorch import Trainer

from litrl.common import hub_upload
from litrl.common.hub_upload import DATASET_REPO_TYPE, MODEL_REPO_TYPE, RunUploader
from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.logger import LitRLLogger
from litrl.schema.callback import Metric
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor

LFS_ERROR = "Error while uploading 'model.pt' to the Hub."


def failing_commit_api(failing_repo_type: str) -> MagicMock:
    """Stand in for the Hugging Face client of an empty repository whose commits of one type fail on a file."""

    def create_commit(*, repo_type: str, **_: object) -> None:
        if repo_type == failing_repo_type:
            raise RuntimeError(LFS_ERROR)

    api = MagicMock()
    api.list_repo_files.return_value = []
    api.create_commit.side_effect = create_commit
    return api


@pytest.fixture()
def _repos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
    monkeypatch.setenv("HF_DATASET_REPO", "someone/datasets")


@pytest.mark.usefixtures("_repos")
@pytest.mark.parametrize("repo_type", [MODEL_REPO_TYPE, DATASET_REPO_TYPE])
def test_failed_commit_fails_the_upload(
    post_training_huggingface_callback: HuggingfaceCallback,
    monkeypatch: pytest.MonkeyPatch,
    repo_type: str,
) -> None:
    uploader = post_training_huggingface_callback.uploader
    monkeypatch.setattr(uploader, "hf_api", failing_commit_api(repo_type))
    monkeypatch.setattr(uploader, "upload_model", True)
    monkeypatch.setattr(uploader, "upload_dataset", True)

    with pytest.raises(RuntimeError, match=LFS_ERROR):
        uploader.upload(post_training_huggingface_callback.best_model_path, best_model_score=1.0)


@pytest.mark.usefixtures("_repos")
def test_failed_model_commit_leaves_no_logs_on_the_hub(
    post_training_huggingface_callback: HuggingfaceCallback,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploader = post_training_huggingface_callback.uploader
    api = failing_commit_api(MODEL_REPO_TYPE)
    monkeypatch.setattr(uploader, "hf_api", api)
    monkeypatch.setattr(uploader, "upload_model", True)

    with pytest.raises(RuntimeError, match=LFS_ERROR):
        uploader.upload(post_training_huggingface_callback.best_model_path, best_model_score=1.0)

    api.upload_folder.assert_not_called()


@pytest.mark.usefixtures("_repos")
def test_run_without_a_checkpoint_is_not_published(
    post_training_huggingface_callback: HuggingfaceCallback,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploader = post_training_huggingface_callback.uploader
    api = failing_commit_api(DATASET_REPO_TYPE)
    monkeypatch.setattr(uploader, "hf_api", api)
    monkeypatch.setattr(uploader, "upload_model", True)

    with pytest.raises(FileNotFoundError):
        uploader.upload(best_model_path="", best_model_score=1.0)

    api.create_commit.assert_not_called()


@pytest.mark.usefixtures("_repos")
def test_missing_log_dir_fails_the_logs_upload(
    post_training_huggingface_callback: HuggingfaceCallback,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploader = post_training_huggingface_callback.uploader
    # The real client checks the folder before it connects; its endpoint is one that nothing listens on.
    monkeypatch.setattr(uploader, "hf_api", HfApi(endpoint="http://127.0.0.1:9", token=False))
    monkeypatch.setattr(uploader.run, "log_dir", tmp_path.joinpath("missing"))

    with pytest.raises(ValueError, match="is not a directory"):
        uploader.add_logs()


@pytest.mark.usefixtures("_repos")
def test_failed_upload_at_the_end_of_a_fit_keeps_the_local_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hub_upload, "HfApi", MagicMock(return_value=failing_commit_api(MODEL_REPO_TYPE)))
    callback = HuggingfaceCallback()
    mlflow_logger = LitRLLogger(save_dir=str(tmp_path))
    trainer = Trainer(callbacks=[callback], logger=mlflow_logger, max_epochs=2, enable_progress_bar=False)

    with pytest.raises(RuntimeError, match=LFS_ERROR):
        trainer.fit(BoringValRewardLoggingActor())

    run_dir = tmp_path.joinpath(str(mlflow_logger.experiment_id), str(mlflow_logger.run_id))
    assert Path(callback.best_model_path) == run_dir.joinpath("checkpoints", "val_reward=1.00__epoch=1__step=128.ckpt")
    assert Path(callback.best_model_path).is_file()
    run = mlflow_logger.experiment.get_run(mlflow_logger.run_id)
    assert run.data.metrics[Metric.VAL_REWARD.value] == 1.0
    assert run.info.status == "FAILED"
    assert callback.uploader.hf_api.create_commit.call_count == 1  # type: ignore[attr-defined]


class FailingInSecondEpoch(BoringValRewardLoggingActor):
    def on_train_epoch_start(self) -> None:
        if self.current_epoch == 1:
            raise InterruptedTrainingError


class InterruptedTrainingError(Exception):
    pass


def test_run_failing_in_training_uploads_its_best_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    upload = MagicMock()
    monkeypatch.setattr(RunUploader, "upload", upload)
    callback = HuggingfaceCallback(upload_model=False, upload_dataset=False)
    trainer = Trainer(
        callbacks=[callback], logger=LitRLLogger(save_dir=str(tmp_path)), max_epochs=2, enable_progress_bar=False
    )

    with pytest.raises(InterruptedTrainingError):
        trainer.fit(FailingInSecondEpoch())

    upload.assert_called_once_with(callback.best_model_path, 0.0)
    assert Path(callback.best_model_path).name == "val_reward=0.00__epoch=0__step=64.ckpt"


@pytest.mark.usefixtures("_repos")
def test_failed_upload_of_a_run_failing_in_training_ends_the_mlflow_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub_upload, "HfApi", MagicMock(return_value=failing_commit_api(MODEL_REPO_TYPE)))
    mlflow_logger = LitRLLogger(save_dir=str(tmp_path))
    trainer = Trainer(callbacks=[HuggingfaceCallback()], logger=mlflow_logger, max_epochs=2, enable_progress_bar=False)

    with pytest.raises(RuntimeError, match=LFS_ERROR):
        trainer.fit(FailingInSecondEpoch())

    assert mlflow_logger.experiment.get_run(mlflow_logger.run_id).info.status == "FAILED"


class FailingInSecondStep(BoringValRewardLoggingActor):
    def on_train_batch_start(self, batch: object, batch_idx: int) -> None:
        del batch
        if batch_idx == 1:
            raise InterruptedTrainingError


def test_run_failing_before_its_first_validation_saves_its_exception_checkpoint(tmp_path: Path) -> None:
    checkpoints = tmp_path.joinpath("checkpoints")
    callback = HuggingfaceCallback(
        upload_model=False, upload_dataset=False, local_path=checkpoints, save_on_exception=True
    )
    trainer = Trainer(
        callbacks=[callback], logger=LitRLLogger(save_dir=str(tmp_path)), max_epochs=1, enable_progress_bar=False
    )

    with pytest.raises(InterruptedTrainingError):
        trainer.fit(FailingInSecondStep())

    assert callback.best_model_score is None
    assert [path.name for path in checkpoints.glob("*.ckpt")] == ["val_reward=0.00__epoch=0__step=1.ckpt"]


@pytest.mark.parametrize("video_folder", ["other_epoch_only", "missing"])
def test_run_without_a_video_of_its_best_epoch_is_not_published(
    post_training_huggingface_callback: HuggingfaceCallback,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    video_folder: str,
) -> None:
    uploader = post_training_huggingface_callback.uploader
    mp4_dir = tmp_path.joinpath(video_folder)
    if video_folder == "other_epoch_only":
        mp4_dir.mkdir()
        mp4_dir.joinpath("rl_video-epoch-0.mp4").touch()
    monkeypatch.setattr(uploader.run, "mp4_dir", mp4_dir)

    with pytest.raises(FileNotFoundError, match="No video of epoch 1"):
        uploader.add_video("val_reward=1.00__epoch=1__step=128.ckpt")
