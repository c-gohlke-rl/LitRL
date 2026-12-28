from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generator

import pytest
from fastapi.testclient import TestClient
from src import app as app_module
from src import app_state

from litrl.common.config import ConfigId, get_config
from litrl.model.make import make_model

if TYPE_CHECKING:
    from fastapi import FastAPI

ALICE = {"X-Game-Id": "alice"}


class FakeHub:
    """Stands in for the model repo, from which the real `load` downloads the policy's checkpoint and configs."""

    loaded = 0
    is_down = False

    @staticmethod
    def load(*_: object) -> Any:
        if FakeHub.is_down:
            raise ConnectionError
        FakeHub.loaded += 1
        return make_model(get_config(ConfigId.MASAC_CONNECT_FOUR))


def sac_move(client: TestClient) -> int:
    client.post("/connect_four/play", params={"action": 3}, headers=ALICE)
    return client.post("/connect_four/bot_play", json={"agent_type": "sac"}, headers=ALICE).status_code


class TestPolicyAtStartup:
    @pytest.fixture(autouse=True)
    def _fake_hub(self, monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
        FakeHub.loaded = 0
        FakeHub.is_down = False
        monkeypatch.setattr(app_state, "load", FakeHub.load)
        monkeypatch.setattr(app_state, "best_run_id", lambda *_: "run")
        monkeypatch.setattr(app_module, "get_hf_client", lambda: None)
        app_module._games.clear()
        app_state.best_sac_agent.cache_clear()
        yield
        app_state.best_sac_agent.cache_clear()  # do not leave the fake behind for other tests

    def test_policy_is_loaded_at_startup_and_not_again_by_the_first_sac_move(self, app: FastAPI) -> None:
        with TestClient(app) as client:
            assert FakeHub.loaded == 1
            assert sac_move(client) == 200
        assert FakeHub.loaded == 1

    def test_backend_starts_without_the_hub_and_loads_the_policy_once_it_is_back(self, app: FastAPI) -> None:
        FakeHub.is_down = True
        with TestClient(app) as client:
            assert client.get(url="/connect_four/observe", headers=ALICE).status_code == 200
            FakeHub.is_down = False
            assert sac_move(client) == 200
        assert FakeHub.loaded == 1
