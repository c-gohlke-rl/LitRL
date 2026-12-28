from pathlib import Path

import pytest
from lightning import Trainer
from lightning.pytorch.demos.boring_classes import BoringModel

from litrl.common.logger import LitRLLogger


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
