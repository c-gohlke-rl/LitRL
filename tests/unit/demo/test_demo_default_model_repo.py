from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
import yaml
from huggingface_hub.errors import EntryNotFoundError
from src.huggingface import get_files
from src.huggingface.get_environments import get_environments

from litrl.common import load
from litrl.common.hub_upload import DEFAULT_MODEL_REPO
from litrl.model.sac.model import Sac

if TYPE_CHECKING:
    from pathlib import Path

    from huggingface_hub import HfApi

ENV_ID = "CartPole-v1"
RESULTS = f"models/{ENV_ID}/Sac/v{Sac.hub_version}/results.yaml"


class FakeHfApi:
    """Records the repositories it is asked for, and serves one environment's results from a local file."""

    repo_ids: list[str]
    results_path: Path

    def __init__(self, token: str | None = None) -> None:
        del token

    def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
        del repo_type
        self.repo_ids.append(repo_id)
        return [RESULTS]

    def hf_hub_download(self, repo_id: str, filename: str, repo_type: str = "model") -> str:
        del repo_type
        self.repo_ids.append(repo_id)
        if filename.endswith("results.yaml") and filename != RESULTS:
            raise EntryNotFoundError(filename)
        return str(self.results_path)


@pytest.fixture()
def hf_api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeHfApi:
    FakeHfApi.repo_ids = []
    FakeHfApi.results_path = tmp_path.joinpath("results.yaml")
    FakeHfApi.results_path.write_text(yaml.safe_dump({"run": 1.0}))
    monkeypatch.setattr(get_files, "HfApi", FakeHfApi)
    monkeypatch.setattr(load, "HfApi", FakeHfApi)
    return FakeHfApi()


@pytest.mark.parametrize("configured", [None, "someone/models"])
def test_backend_reads_the_configured_repo_or_the_published_one(
    monkeypatch: pytest.MonkeyPatch,
    hf_api: FakeHfApi,
    configured: str | None,
) -> None:
    if configured is None:
        monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    else:
        monkeypatch.setenv("HF_MODEL_REPO", configured)

    assert get_environments(cast("HfApi", hf_api)) == [ENV_ID]
    get_files.get_best(ENV_ID)

    assert set(hf_api.repo_ids) == {configured or DEFAULT_MODEL_REPO}
