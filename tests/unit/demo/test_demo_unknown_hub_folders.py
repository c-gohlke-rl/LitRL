from __future__ import annotations

from typing import TYPE_CHECKING, Generator

import pytest
import yaml
from src import app as app_module
from src.huggingface import get_files, huggingface_client

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient

KNOWN_ENV = "CartPole-v1"
UNKNOWN_ENV = "Pong-v5"
VIDEO = b"not really a video"


class FakeHfApi:
    """Serves a model repo that holds a known and an unknown environment, each with a known and an unknown model."""

    folder: Path

    def __init__(self, token: str | None = None) -> None:
        del token

    def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
        del repo_id, repo_type
        return [f"models/{KNOWN_ENV}/results.yaml", f"models/{UNKNOWN_ENV}/results.yaml"]

    def hf_hub_download(self, repo_id: str, repo_type: str, filename: str) -> str:
        del repo_id, repo_type
        return str(self.folder.joinpath(filename.rsplit("/", maxsplit=1)[-1]))


@pytest.fixture(autouse=True)
def _fake_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[None, None, None]:
    FakeHfApi.folder = tmp_path
    tmp_path.joinpath("results.yaml").write_text(yaml.safe_dump({"Sac": 1.0, "Ppo": 2.0}))
    tmp_path.joinpath("video.mp4").write_bytes(VIDEO)
    monkeypatch.setattr(huggingface_client, "HfApi", FakeHfApi)
    monkeypatch.setattr(get_files, "HfApi", FakeHfApi)
    monkeypatch.setattr(get_files, "best_run_id", lambda *_: "run")
    app_module.get_hf_client.cache_clear()
    yield
    app_module.get_hf_client.cache_clear()  # do not leave the fake behind for other tests


def test_known_env_is_served_next_to_unknown_folders(client: TestClient) -> None:
    response = client.get(url="/get_huggingface_video", params={"env_id": KNOWN_ENV})
    assert response.status_code == 200
    assert response.content == VIDEO


def test_unknown_env_is_rejected(client: TestClient) -> None:
    response = client.get(url="/get_huggingface_video", params={"env_id": UNKNOWN_ENV})
    assert response.status_code == 422
