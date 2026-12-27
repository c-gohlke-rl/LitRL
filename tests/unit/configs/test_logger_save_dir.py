from pathlib import Path

import pytest

from litrl.common.config import ConfigId, get_config


@pytest.mark.parametrize("name", ConfigId)
def test_runs_are_logged_to_the_home_directory(name: ConfigId) -> None:
    assert get_config(name).trainer.logger.save_dir == str(Path.home().joinpath("mlflow"))


def test_a_store_uri_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a URI"):
        get_config(ConfigId.SAC_CARTPOLE, overrides=[f"trainer.logger.save_dir={tmp_path.as_uri()}"])
