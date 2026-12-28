from pathlib import Path

import pytest
from lightning import Trainer
from lightning.pytorch.demos.boring_classes import BoringModel

from litrl.common.logger import LitRLLogger
from litrl.schema.logger import LoggerSchema


def test_a_relative_save_dir_is_a_store_in_the_working_directory() -> None:
    logger = LitRLLogger(save_dir="mlruns")
    trainer = Trainer(logger=logger, max_epochs=1, enable_progress_bar=False)

    trainer.fit(BoringModel())

    run_dir = Path.cwd().joinpath("mlruns", str(logger.experiment_id), str(logger.run_id))
    assert run_dir.joinpath("meta.yaml").is_file()
    assert list(run_dir.joinpath("checkpoints").glob("*.ckpt")) != []
    assert [path.name for path in Path.cwd().iterdir()] == ["mlruns"]


@pytest.mark.parametrize("save_dir", ["file:///store", "file:/store", "file:store"])
def test_a_store_uri_is_rejected(save_dir: str) -> None:
    with pytest.raises(ValueError, match="not a URI"):
        LitRLLogger(save_dir=save_dir)


def test_a_save_dir_under_the_home_directory_holds_the_whole_run(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    home: Path = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    logger = LitRLLogger(save_dir=LoggerSchema(save_dir="~/store").save_dir)
    trainer = Trainer(logger=logger, max_epochs=1, enable_progress_bar=False)

    trainer.fit(BoringModel())

    run_dir = home.joinpath("store", str(logger.experiment_id), str(logger.run_id))
    assert run_dir.joinpath("meta.yaml").is_file()
    assert list(run_dir.joinpath("checkpoints").glob("*.ckpt")) != []
    assert list(Path.cwd().iterdir()) == []


def test_an_unexpanded_home_directory_is_rejected(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    home: Path = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))

    with pytest.raises(ValueError, match="not expanded"):
        LitRLLogger(save_dir="~/store")

    assert list(Path.cwd().iterdir()) == []
    assert list(home.iterdir()) == []
