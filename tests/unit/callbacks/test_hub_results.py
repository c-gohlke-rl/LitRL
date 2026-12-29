from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from litrl.common.hub_upload import RunUploader, TrainingRun
from litrl.common.load import load_env_config
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor

MODEL_RESULTS = "models/CartPole-v1/SomeModel/v1/results.yaml"


@pytest.fixture()
def published(tmp_path: Path) -> dict[str, Path]:
    """Results files as the Hub client downloads them into its cache."""
    files = {MODEL_RESULTS: tmp_path / "cache" / "model.yaml"}
    files[MODEL_RESULTS].parent.mkdir()
    files[MODEL_RESULTS].write_text(yaml.dump({"older-run": 5.0}))
    return files


@pytest.fixture()
def uploader(tmp_path: Path, published: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> RunUploader:
    monkeypatch.setenv("HF_MODEL_REPO", "someone/models")
    run = TrainingRun(
        cfg=BoringValRewardLoggingActor.default_config,
        env_cfg=BoringValRewardLoggingActor.default_env_config,
        run_id="some-run",
        model_identifier="SomeModel",
        hub_version=1,
        log_dir=tmp_path / "mlruns",
        mp4_dir=None,
    )
    run_uploader = RunUploader(run, upload_model=True)
    run_uploader.staging_dir = tmp_path

    def download(filename: str, **_: Any) -> str:
        return str(published[filename])

    api = MagicMock()
    api.list_repo_files.return_value = list(published)
    api.hf_hub_download.side_effect = download
    run_uploader.hf_api = api
    return run_uploader


def committed(run_uploader: RunUploader) -> dict[str, Any]:
    (operation,) = run_uploader.model_operations
    with Path(str(operation.path_or_fileobj)).open() as file:
        return {"path": operation.path_in_repo, "results": yaml.safe_load(file)}


def test_run_score_is_added_to_the_models_runs(uploader: RunUploader) -> None:
    uploader.add_model_results(6.0)
    assert committed(uploader) == {"path": MODEL_RESULTS, "results": {"older-run": 5.0, "some-run": 6.0}}


def test_new_run_is_listed_after_the_published_ones(uploader: RunUploader, published: dict[str, Path]) -> None:
    published[MODEL_RESULTS].write_text("z-run: 5.0\na-run: 5.0\n")
    uploader.add_model_results(5.0)
    assert list(committed(uploader)["results"]) == ["z-run", "a-run", "some-run"]


def test_downloaded_results_are_not_modified(uploader: RunUploader, published: dict[str, Path]) -> None:
    before = {name: path.read_text() for name, path in published.items()}
    uploader.add_model_results(6.0)
    assert {name: path.read_text() for name, path in published.items()} == before


def test_run_of_a_new_hub_version_starts_its_own_results(uploader: RunUploader) -> None:
    new_version = RunUploader(dataclasses.replace(uploader.run, hub_version=2), upload_model=True)
    new_version.staging_dir = uploader.staging_dir
    new_version.hf_api = uploader.hf_api
    new_version.add_model_results(1.0)
    assert committed(new_version) == {
        "path": "models/CartPole-v1/SomeModel/v2/results.yaml",
        "results": {"some-run": 1.0},
    }


def test_env_config_reads_back_from_its_upload(uploader: RunUploader) -> None:
    uploader.add_env_config()
    (operation,) = uploader.model_operations
    assert operation.path_in_repo == "models/CartPole-v1/SomeModel/v1/some-run/env_config.yaml"
    assert load_env_config(Path(str(operation.path_or_fileobj))) == uploader.run.env_cfg


def test_empty_model_results_list_the_run(uploader: RunUploader, published: dict[str, Path]) -> None:
    published[MODEL_RESULTS].write_text("")
    uploader.add_model_results(6.0)
    assert committed(uploader) == {"path": MODEL_RESULTS, "results": {"some-run": 6.0}}
