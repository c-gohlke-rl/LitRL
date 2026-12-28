from __future__ import annotations

from typing import TYPE_CHECKING, Generator

import pytest
from fastapi.testclient import TestClient
from src import app as app_module

from litrl.env.typing import PettingZooId

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi import FastAPI

ENV_ID = "LunarLander-v3"
VIDEO = b"not really a video"


class FakeHuggingFaceClient:
    """Stands in for the real client, which lists the model repo and downloads videos when created."""

    created = 0
    hub_is_down = False
    video_path: Path

    def __init__(self) -> None:
        if self.hub_is_down:
            raise ConnectionError
        type(self).created += 1
        self.mp4_paths = {ENV_ID: self.video_path, PettingZooId.CONNECT_FOUR.value: self.video_path}


class TestHuggingFaceClient:
    @pytest.fixture(autouse=True)
    def _fake_client(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[None, None, None]:
        FakeHuggingFaceClient.created = 0
        FakeHuggingFaceClient.hub_is_down = False
        FakeHuggingFaceClient.video_path = tmp_path.joinpath("demo.mp4")
        FakeHuggingFaceClient.video_path.write_bytes(VIDEO)
        monkeypatch.setattr(app_module, "HuggingFaceClient", FakeHuggingFaceClient)
        monkeypatch.setattr(app_module, "best_sac_agent", lambda: None)  # startup loads the policy from the Hub
        app_module.get_hf_client.cache_clear()
        yield
        app_module.get_hf_client.cache_clear()  # do not leave the fake behind for other tests

    def test_client_is_created_once_for_all_requests(self, client: TestClient) -> None:
        for _ in range(3):
            response = client.get(url="/get_huggingface_video", params={"env_id": ENV_ID})
            assert response.status_code == 200
            assert response.content == VIDEO
        assert FakeHuggingFaceClient.created == 1

    def test_video_environments_lists_the_single_player_environments_with_a_video(self, client: TestClient) -> None:
        response = client.get(url="/video_environments")
        assert response.status_code == 200
        assert response.json() == [ENV_ID]

    def test_client_is_created_at_startup_and_not_again_by_the_first_request(self, app: FastAPI) -> None:
        with TestClient(app) as client:
            assert FakeHuggingFaceClient.created == 1
            assert client.get(url="/video_environments").json() == [ENV_ID]
        assert FakeHuggingFaceClient.created == 1

    def test_backend_starts_without_the_hub_and_creates_the_client_once_it_is_back(self, app: FastAPI) -> None:
        FakeHuggingFaceClient.hub_is_down = True
        with TestClient(app) as client:
            assert client.get(url="/connect_four/observe", headers={"X-Game-Id": "alice"}).status_code == 200
            FakeHuggingFaceClient.hub_is_down = False
            assert client.get(url="/video_environments").json() == [ENV_ID]
        assert FakeHuggingFaceClient.created == 1
