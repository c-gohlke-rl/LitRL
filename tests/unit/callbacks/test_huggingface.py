from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, cast
from unittest.mock import MagicMock

if TYPE_CHECKING:
    import pytest
    from lightning.pytorch import Trainer
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.callbacks.model_summary import ModelSummary
from lightning.pytorch.loggers import MLFlowLogger

from litrl.common.huggingface import HuggingfaceCallback
from litrl.common.load import load_model_config
from litrl.model.typing import ModelId


def empty_repo_api() -> MagicMock:
    """Stand in for the Hugging Face client of a model repository that holds no results yet."""
    api = MagicMock()
    api.list_repo_files.return_value = []
    return api


class TestHuggingfaceCallback:
    def test_logged_best_model(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        assert isinstance(post_training_huggingface_callback.best_model_path, str)
        assert post_training_huggingface_callback.best_model_score == 1

    def test_run_id(
        self,
        huggingface_callback: HuggingfaceCallback,
        mlflow_trainer: Trainer,
    ) -> None:
        run_id = huggingface_callback.get_run_id(mlflow_trainer)
        assert isinstance(mlflow_trainer.logger, MLFlowLogger)
        assert run_id is not None
        assert run_id == mlflow_trainer.logger.run_id

    def test_update_config(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback.uploader.add_config()
        assert len(post_training_huggingface_callback.uploader.model_operations) == 1
        commit = post_training_huggingface_callback.uploader.model_operations[0]
        local_readme_path = Path(str(commit.path_or_fileobj))
        assert local_readme_path.exists()
        assert local_readme_path.suffix == ".yaml"
        hf_path = Path(commit.path_in_repo)
        assert hf_path.suffix == ".yaml"
        # The file holds plain data and reads back into the same config.
        assert "!!python" not in local_readme_path.read_text()
        assert load_model_config(local_readme_path, ModelId.SAC) == post_training_huggingface_callback.uploader.run.cfg

    def test_update_readme(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback.uploader.add_readme(best_model_score=1.0)
        assert len(post_training_huggingface_callback.uploader.model_operations) == 1
        commit = post_training_huggingface_callback.uploader.model_operations[0]
        local_readme_path = Path(str(commit.path_or_fileobj))
        assert local_readme_path.exists()
        assert local_readme_path.suffix == ".md"
        hf_path = Path(commit.path_in_repo)
        assert hf_path.suffix == ".md"

    def test_update_model(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
    ) -> None:
        post_training_huggingface_callback.uploader.add_checkpoint(post_training_huggingface_callback.best_model_path)
        assert len(post_training_huggingface_callback.uploader.model_operations) == 1
        commit = post_training_huggingface_callback.uploader.model_operations[0]
        local_model_path = Path(str(commit.path_or_fileobj))
        published = torch.load(local_model_path, weights_only=False)
        best = torch.load(post_training_huggingface_callback.best_model_path, weights_only=False)
        assert published["state_dict"].keys() == best["state_dict"].keys()
        hf_path = Path(commit.path_in_repo)
        assert hf_path.suffix == ".pt"

    def test_env_results(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
        monkeypatch.setattr(post_training_huggingface_callback.uploader, "hf_api", empty_repo_api())
        post_training_huggingface_callback.uploader.add_env_results(1.0)
        assert len(post_training_huggingface_callback.uploader.model_operations) == 1
        commit = post_training_huggingface_callback.uploader.model_operations[0]
        assert isinstance(commit.path_or_fileobj, str)
        local_buffer_path = Path(str(commit.path_or_fileobj))
        assert local_buffer_path.exists()
        assert local_buffer_path.suffix == ".yaml"

    def test_model_results(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
        monkeypatch.setattr(post_training_huggingface_callback.uploader, "hf_api", empty_repo_api())
        post_training_huggingface_callback.uploader.add_model_results(1.0)
        assert len(post_training_huggingface_callback.uploader.model_operations) == 1
        commit = post_training_huggingface_callback.uploader.model_operations[0]
        assert isinstance(commit.path_or_fileobj, str)
        local_buffer_path = Path(str(commit.path_or_fileobj))
        assert local_buffer_path.exists()
        assert local_buffer_path.suffix == ".yaml"

    def test_logs(
        self,
        mlflow_post_training_trainer: Trainer,
    ) -> None:
        callbacks = cast(List[Callback], mlflow_post_training_trainer.callbacks)  # type: ignore[attr-defined]
        assert len(callbacks) == 2
        hf_callback = None
        for callback in callbacks:
            if isinstance(callback, HuggingfaceCallback):
                hf_callback = callback
            else:
                assert isinstance(callback, ModelSummary)
        del hf_callback
        # don't call update_logs, it will upload to hf because GitCommitAdd operation doesn't accept folders

    def test_upload_commits_the_files_of_the_run(
        self,
        post_training_huggingface_callback: HuggingfaceCallback,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
        uploader = post_training_huggingface_callback.uploader
        api = empty_repo_api()
        monkeypatch.setattr(uploader, "hf_api", api)
        monkeypatch.setattr(uploader, "upload_model", True)

        uploader.upload(post_training_huggingface_callback.best_model_path, best_model_score=1.0)

        (model_commit,) = api.create_commit.call_args_list
        run_dir = f"models/CartPole-v1/BoringValRewardLoggingActor/{uploader.run.run_id}"
        assert {operation.path_in_repo for operation in model_commit.kwargs["operations"]} == {
            "models/CartPole-v1/results.yaml",
            "models/CartPole-v1/BoringValRewardLoggingActor/results.yaml",
            f"{run_dir}/model.pt",
            f"{run_dir}/README.md",
            f"{run_dir}/model_config.yaml",
            f"{run_dir}/env_config.yaml",
        }
