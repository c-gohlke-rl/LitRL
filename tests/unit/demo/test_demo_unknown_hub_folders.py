from __future__ import annotations

from typing import TYPE_CHECKING, Generator

import pytest
import yaml
from huggingface_hub.errors import EntryNotFoundError
from src import app as app_module
from src.huggingface import get_files, huggingface_client

from litrl.common import load
from litrl.model.sac.masac import MaSac
from litrl.model.sac.model import Sac

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient

KNOWN_ENV = "CartPole-v1"
UNKNOWN_ENV = "Pong-v5"
ENV_OF_ANOTHER_VERSION = "LunarLander-v3"
VIDEO = b"not really a video"
OTHER_VIDEO = b"the video of a run that is not the best one this version can load"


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


def publish(folder: Path, version_dir: str, runs: dict[str, tuple[float, bytes]]) -> None:
    """Write the results file of a version folder and the video of each of its runs."""
    for run_id, (_, video) in runs.items():
        run_dir = folder.joinpath("models", version_dir, run_id)
        run_dir.mkdir(parents=True)
        run_dir.joinpath("video.mp4").write_bytes(video)
    scores = {run_id: score for run_id, (score, _) in runs.items()}
    folder.joinpath("models", version_dir, "results.yaml").write_text(yaml.safe_dump(scores))


@pytest.fixture(autouse=True)
def _fake_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[None, None, None]:
    FakeHfApi.folder = tmp_path
    publish(tmp_path, f"{KNOWN_ENV}/Sac/v{Sac.hub_version}", {"best": (1.0, VIDEO), "worse": (0.5, OTHER_VIDEO)})
    publish(tmp_path, f"{KNOWN_ENV}/MaSac/v{MaSac.hub_version}", {"run": (0.7, OTHER_VIDEO)})
    publish(tmp_path, f"{KNOWN_ENV}/Sac/v{Sac.hub_version + 1}", {"run": (2.0, OTHER_VIDEO)})
    publish(tmp_path, f"{KNOWN_ENV}/Ppo/v1", {"run": (2.0, OTHER_VIDEO)})
    publish(tmp_path, f"{UNKNOWN_ENV}/Sac/v{Sac.hub_version}", {"run": (2.0, OTHER_VIDEO)})
    publish(tmp_path, f"{ENV_OF_ANOTHER_VERSION}/Sac/v{Sac.hub_version + 1}", {"run": (2.0, OTHER_VIDEO)})
    monkeypatch.setattr(huggingface_client, "HfApi", FakeHfApi)
    monkeypatch.setattr(get_files, "HfApi", FakeHfApi)
    monkeypatch.setattr(load, "HfApi", FakeHfApi)
    app_module.get_hf_client.cache_clear()
    yield
    app_module.get_hf_client.cache_clear()  # do not leave the fake behind for other tests


def test_best_run_is_picked_among_the_known_models_of_this_version(client: TestClient) -> None:
    response = client.get(url="/get_huggingface_video", params={"env_id": KNOWN_ENV})
    assert response.status_code == 200
    assert response.content == VIDEO


def test_only_envs_with_a_run_of_this_version_are_listed(client: TestClient) -> None:
    response = client.get(url="/video_environments")
    assert response.status_code == 200
    assert response.json() == [KNOWN_ENV]


def test_unknown_env_is_rejected(client: TestClient) -> None:
    response = client.get(url="/get_huggingface_video", params={"env_id": UNKNOWN_ENV})
    assert response.status_code == 422
