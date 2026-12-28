from __future__ import annotations

from typing import TYPE_CHECKING, Generator

import pytest
import yaml
from huggingface_hub.errors import EntryNotFoundError
from loguru import logger
from src import app as app_module
from src.huggingface import get_files, huggingface_client

from litrl.common import load

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient

PUBLISHED_ENV = "CartPole-v1"
ENV_WITHOUT_MODEL_RESULTS = "LunarLander-v3"
ENV_OF_EMPTY_MODEL_RESULTS = "BreakoutNoFrameskip-v4"
ENV_OF_EMPTY_RESULTS = "ConnectFour-v3"
ENVS = [ENV_WITHOUT_MODEL_RESULTS, ENV_OF_EMPTY_MODEL_RESULTS, ENV_OF_EMPTY_RESULTS, PUBLISHED_ENV]
VIDEO = b"not really a video"


class FakeHfApi:
    """Serves the model repo from a local folder; a file that is not in the folder is not on the Hub."""

    folder: Path

    def __init__(self, token: str | None = None) -> None:
        del token

    def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
        del repo_id, repo_type
        return [f"models/{env}/results.yaml" for env in ENVS]

    def hf_hub_download(self, repo_id: str, filename: str, repo_type: str = "model") -> str:
        del repo_id, repo_type
        path = self.folder.joinpath(filename)
        if not path.exists():
            raise EntryNotFoundError(filename)
        return str(path)


def publish(folder: Path, filename: str, content: bytes) -> None:
    path = folder.joinpath(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


@pytest.fixture(autouse=True)
def warnings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[list[str], None, None]:
    """Fake a Hub where only one of four environments is published whole, and collect the backend's warnings."""
    FakeHfApi.folder = tmp_path
    env_results = yaml.safe_dump({"Sac": 1.0}).encode()
    publish(tmp_path, f"models/{PUBLISHED_ENV}/results.yaml", env_results)
    publish(tmp_path, f"models/{PUBLISHED_ENV}/Sac/results.yaml", yaml.safe_dump({"run": 1.0}).encode())
    publish(tmp_path, f"models/{PUBLISHED_ENV}/Sac/run/video.mp4", VIDEO)
    publish(tmp_path, f"models/{ENV_WITHOUT_MODEL_RESULTS}/results.yaml", env_results)
    publish(tmp_path, f"models/{ENV_OF_EMPTY_MODEL_RESULTS}/results.yaml", env_results)
    publish(tmp_path, f"models/{ENV_OF_EMPTY_MODEL_RESULTS}/Sac/results.yaml", b"")
    publish(tmp_path, f"models/{ENV_OF_EMPTY_RESULTS}/results.yaml", b"")
    monkeypatch.setattr(huggingface_client, "HfApi", FakeHfApi)
    monkeypatch.setattr(get_files, "HfApi", FakeHfApi)
    monkeypatch.setattr(load, "HfApi", FakeHfApi)
    app_module.get_hf_client.cache_clear()
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(sink)
    app_module.get_hf_client.cache_clear()  # do not leave the fake behind for other tests


def test_published_env_is_served_next_to_half_published_envs(client: TestClient) -> None:
    response = client.get(url="/get_huggingface_video", params={"env_id": PUBLISHED_ENV})
    assert response.status_code == 200
    assert response.content == VIDEO


def test_half_published_envs_are_not_listed(client: TestClient) -> None:
    response = client.get(url="/video_environments")
    assert response.status_code == 200
    assert response.json() == [PUBLISHED_ENV]


@pytest.mark.parametrize(
    ("env", "reason"),
    [
        (ENV_WITHOUT_MODEL_RESULTS, "its best model Sac has no run in its results.yaml"),
        (ENV_OF_EMPTY_MODEL_RESULTS, "its best model Sac has no run in its results.yaml"),
        (ENV_OF_EMPTY_RESULTS, "its results.yaml is empty"),
    ],
)
def test_half_published_env_is_not_found_and_is_warned_about(
    client: TestClient,
    warnings: list[str],
    env: str,
    reason: str,
) -> None:
    response = client.get(url="/get_huggingface_video", params={"env_id": env})
    assert response.status_code == 404
    assert f"Skipping models/{env}: {reason}" in [message.strip() for message in warnings]
