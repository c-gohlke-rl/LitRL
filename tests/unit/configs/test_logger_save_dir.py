from pathlib import Path

import pytest

from litrl.common.config import ConfigId, get_config


@pytest.mark.parametrize("name", ConfigId)
def test_runs_are_logged_to_the_home_directory(name: ConfigId) -> None:
    assert get_config(name).trainer.logger.save_dir == str(Path.home().joinpath("mlflow"))


def test_a_store_uri_is_kept_as_given(tmp_path: Path) -> None:
    config = get_config(ConfigId.SAC_CARTPOLE, overrides=[f"trainer.logger.save_dir={tmp_path.as_uri()}"])
    assert config.trainer.logger.save_dir == tmp_path.as_uri()
