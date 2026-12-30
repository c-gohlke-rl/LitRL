from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from huggingface_hub.utils._paths import filter_repo_objects
from lightning.pytorch import Trainer
from mlflow.entities import RunStatus

from litrl.common import hub_upload
from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.logger import LitRLLogger
from litrl.schema.callback import CheckpointMode, Metric
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor


def test_logs_upload_from_a_store_whose_experiment_is_not_mlflows_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
    # MLflow numbers the experiment 0 only in a store directory that it creates itself.
    mlflow_logger = LitRLLogger(save_dir=str(tmp_path))
    callback = HuggingfaceCallback(mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD, upload_model=False)
    trainer = Trainer(callbacks=[callback], logger=mlflow_logger, max_epochs=1, enable_progress_bar=False)
    trainer.fit(BoringValRewardLoggingActor())
    assert mlflow_logger.experiment_id != "0"
    api = MagicMock()
    monkeypatch.setattr(callback.uploader, "hf_api", api)

    callback.uploader.add_logs()

    upload = api.upload_folder.call_args.kwargs
    assert upload["path_in_repo"] == f"models/CartPole-v1/BoringValRewardLoggingActor/v1/{mlflow_logger.run_id}/mlruns"
    with Path(upload["folder_path"], "meta.yaml").open() as file:
        assert yaml.safe_load(file)["run_id"] == mlflow_logger.run_id


def test_logs_upload_leaves_out_the_training_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
    callback = HuggingfaceCallback(mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD, upload_model=False)
    trainer = Trainer(
        callbacks=[callback], logger=LitRLLogger(save_dir=str(tmp_path)), max_epochs=1, enable_progress_bar=False
    )
    trainer.fit(BoringValRewardLoggingActor())
    api = MagicMock()
    monkeypatch.setattr(callback.uploader, "hf_api", api)

    callback.uploader.add_logs()

    upload = api.upload_folder.call_args.kwargs
    folder = Path(upload["folder_path"])
    files = [path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()]
    assert any(file.startswith("checkpoints/") for file in files)
    uploaded = list(
        filter_repo_objects(
            files, allow_patterns=upload.get("allow_patterns"), ignore_patterns=upload.get("ignore_patterns")
        )
    )
    assert "meta.yaml" in uploaded
    assert [file for file in uploaded if file.startswith("checkpoints/")] == []


class InterruptedTrainingError(Exception):
    pass


class FailingInSecondEpoch(BoringValRewardLoggingActor):
    def on_train_epoch_start(self) -> None:
        if self.current_epoch == 1:
            raise InterruptedTrainingError


@pytest.fixture()
def uploaded_statuses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect the status of the MLflow run in each logs folder that a training uploads to a stand-in for the Hub."""
    monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
    statuses: list[str] = []

    def upload_folder(*, folder_path: Path, **_: object) -> None:
        with Path(folder_path, "meta.yaml").open() as file:
            statuses.append(RunStatus.to_string(yaml.safe_load(file)["status"]))

    api = MagicMock()
    api.list_repo_files.return_value = []
    api.upload_folder.side_effect = upload_folder
    monkeypatch.setattr(hub_upload, "HfApi", MagicMock(return_value=api))
    return statuses


def test_logs_of_a_completed_training_are_uploaded_as_a_finished_run(
    tmp_path: Path, uploaded_statuses: list[str]
) -> None:
    callback = HuggingfaceCallback(mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD)
    trainer = Trainer(
        callbacks=[callback], logger=LitRLLogger(save_dir=str(tmp_path)), max_epochs=1, enable_progress_bar=False
    )

    trainer.fit(BoringValRewardLoggingActor())

    assert uploaded_statuses == ["FINISHED"]


def test_logs_of_a_training_that_raised_are_uploaded_as_a_failed_run(
    tmp_path: Path, uploaded_statuses: list[str]
) -> None:
    callback = HuggingfaceCallback(mode=CheckpointMode.MAX, monitor=Metric.VAL_REWARD)
    trainer = Trainer(
        callbacks=[callback], logger=LitRLLogger(save_dir=str(tmp_path)), max_epochs=2, enable_progress_bar=False
    )

    with pytest.raises(InterruptedTrainingError):
        trainer.fit(FailingInSecondEpoch())

    assert uploaded_statuses == ["FAILED"]
