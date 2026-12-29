from __future__ import annotations

from typing import TYPE_CHECKING, Generator

import pytest
import yaml
from huggingface_hub.errors import EntryNotFoundError
from loguru import logger
from src import app as app_module
from src.huggingface import get_files, huggingface_client

from litrl.common import load
from litrl.model.sac.model import Sac

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient

ENV_WITH_VIDEO = "CartPole-v1"
ENV_WITHOUT_RUNS = "LunarLander-v3"
ENV_WITHOUT_VIDEO = "BreakoutNoFrameskip-v4"
SAC_DIR = f"Sac/v{Sac.hub_version}"
VIDEO = b"not really a video"


class FakeHfApi:
    """Serves the model repo from a local folder; a file that is not in the folder is not on the Hub."""

    folder: Path

    def __init__(self, token: str | None = None) -> None:
        del token

    def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
        del repo_id, repo_type
        return [path.relative_to(self.folder).as_posix() for path in self.folder.rglob("*") if path.is_file()]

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
    """Fake a Hub where only one of three environments has a video, and collect the warnings of the backend."""
    FakeHfApi.folder = tmp_path
    results = yaml.safe_dump({"run": 1.0}).encode()
    publish(tmp_path, f"models/{ENV_WITH_VIDEO}/{SAC_DIR}/results.yaml", results)
    publish(tmp_path, f"models/{ENV_WITH_VIDEO}/{SAC_DIR}/run/video.mp4", VIDEO)
    publish(tmp_path, f"models/{ENV_WITHOUT_VIDEO}/{SAC_DIR}/results.yaml", results)
    publish(tmp_path, f"models/{ENV_WITHOUT_RUNS}/{SAC_DIR}/results.yaml", b"")
    monkeypatch.setattr(huggingface_client, "HfApi", FakeHfApi)
    monkeypatch.setattr(get_files, "HfApi", FakeHfApi)
    monkeypatch.setattr(load, "HfApi", FakeHfApi)
    app_module.get_hf_client.cache_clear()
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    yield messages
    logger.remove(sink)
    app_module.get_hf_client.cache_clear()  # do not leave the fake behind for other tests


def test_env_with_a_video_is_served_next_to_envs_without_one(client: TestClient) -> None:
    response = client.get(url="/get_huggingface_video", params={"env_id": ENV_WITH_VIDEO})
    assert response.status_code == 200
    assert response.content == VIDEO


def test_envs_without_a_video_are_not_listed(client: TestClient) -> None:
    response = client.get(url="/video_environments")
    assert response.status_code == 200
    assert response.json() == [ENV_WITH_VIDEO]


@pytest.mark.parametrize(
    ("env", "reason"),
    [
        (ENV_WITHOUT_RUNS, "none of its models has a run that this version can load"),
        (ENV_WITHOUT_VIDEO, f"{SAC_DIR}/run has no video.mp4"),
    ],
)
def test_env_without_a_video_is_not_found_and_is_warned_about(
    client: TestClient,
    warnings: list[str],
    env: str,
    reason: str,
) -> None:
    response = client.get(url="/get_huggingface_video", params={"env_id": env})
    assert response.status_code == 404
    assert any(f"models/{env}" in message and reason in message for message in warnings)
