from pathlib import Path
from unittest.mock import MagicMock

import pytest
from huggingface_hub import HfApi
from lightning.pytorch import Trainer

from litrl.common import hub_upload
from litrl.common.hub_upload import DATASET_REPO_TYPE, MODEL_REPO_TYPE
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
    monkeypatch.setattr(uploader, "hf_api", HfApi(endpoint="http://127.0.0.1:9", token="none"))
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
