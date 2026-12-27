from pathlib import Path
from typing import Generator

import mlflow
import pytest

pytest_plugins = [
    "tests.fixtures.algo.mcts",
    "tests.fixtures.algo.node",
    "tests.fixtures.demo.fastapi",
    "tests.fixtures.env.board",
    "tests.fixtures.env.connect_four",
    "tests.fixtures.lightning.lightning",
]


@pytest.fixture(autouse=True)
def _working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each test from its own temporary directory, where the library's relative output paths end up."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _mlflow_tracking_uri() -> Generator[None, None, None]:
    """Give the global MLflow tracking URI back after a test; training and the Lightning logger both set it."""
    tracking_uri: str = mlflow.get_tracking_uri()
    yield
    mlflow.set_tracking_uri(tracking_uri)
