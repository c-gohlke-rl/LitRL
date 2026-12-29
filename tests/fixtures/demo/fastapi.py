from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient
from src.app import create_app

if TYPE_CHECKING:
    from fastapi import FastAPI


@pytest.fixture()
def app() -> FastAPI:
    app: FastAPI = create_app()  # mypy does not follow `src.*`, the backend's own import name
    return app


@pytest.fixture()
def client(app: FastAPI) -> TestClient:
    return TestClient(app)
