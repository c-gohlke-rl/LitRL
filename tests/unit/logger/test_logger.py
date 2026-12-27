from pathlib import Path

import pytest
from lightning import Trainer
from lightning.pytorch.demos.boring_classes import BoringModel

from litrl.common.logger import LitRLLogger


@pytest.fixture()
def relative_path() -> str:
    return str(Path().joinpath("mlruns"))


@pytest.fixture()
def absolute_path(tmp_path: Path) -> str:
    return str(tmp_path)


@pytest.fixture()
def uri_path(tmp_path: Path) -> str:
    return tmp_path.as_uri()


@pytest.mark.parametrize("path_fixture", ["relative_path", "absolute_path", "uri_path"])
def test_logger_different_path(path_fixture: str, request: pytest.FixtureRequest) -> None:
    path = request.getfixturevalue(path_fixture)
    logger = (LitRLLogger(save_dir=path),)
    trainer = Trainer(
        logger=logger,
        max_epochs=2,
    )
    model = BoringModel()
    trainer.fit(model)
