from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from litrl.common.config import ConfigId, get_config

NOTEBOOKS_DIR = Path(__file__).parents[3].joinpath("notebooks")
TRAINING_NOTEBOOKS = sorted(path for path in NOTEBOOKS_DIR.glob("*/*.ipynb") if "train(config)" in path.read_text())


def notebook_config(notebook: Path) -> tuple[ConfigId, list[str]]:
    """Read the config a training notebook trains: `overrides = [...]` and `get_config(ConfigId.<NAME>, ...)`."""
    config_id: ConfigId | None = None
    overrides: list[str] | None = None
    for cell in json.loads(notebook.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or "get_config(" not in source or "import" in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "overrides":
                overrides = ast.literal_eval(node.value)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "ConfigId":
                config_id = ConfigId[node.attr]
    assert config_id is not None
    assert overrides is not None
    return config_id, overrides


def test_the_training_notebooks_are_found() -> None:
    assert [path.relative_to(NOTEBOOKS_DIR).as_posix() for path in TRAINING_NOTEBOOKS] == [
        "colab/train_lunar_sac.ipynb",
        "example/train_connect_expert_iteration.ipynb",
        "example/train_lunar_sac.ipynb",
    ]


@pytest.mark.parametrize("notebook", TRAINING_NOTEBOOKS, ids=lambda path: path.parent.name + "/" + path.stem)
def test_a_notebook_trains_into_its_own_store(notebook: Path) -> None:
    config_id, overrides = notebook_config(notebook)
    shared_store = get_config(config_id).trainer.logger.save_dir
    assert get_config(config_id, overrides=overrides).trainer.logger.save_dir != shared_store
