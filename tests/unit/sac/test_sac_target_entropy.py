import math
from typing import Any

import pytest
from pydantic import RootModel, ValidationError

from litrl.common.config import ConfigId, get_config
from litrl.model.make import make_model
from litrl.model.sac.model import Sac, target_entropy_scale
from litrl.schema.model import SacConfigSchema

CARTPOLE_ACTIONS = 2
DEFAULT_SCALE = 0.89


def cartpole_sac(overrides: list[str]) -> Sac[Any]:
    model = make_model(get_config(ConfigId.SAC_CARTPOLE, overrides=overrides))
    assert isinstance(model, Sac)
    return model


def test_default_target_entropy_is_constant_and_reachable() -> None:
    model = cartpole_sac(overrides=[])
    assert model.max_entropy == pytest.approx(math.log(CARTPOLE_ACTIONS))
    for training_steps in (0, 1, 10**6):
        assert target_entropy_scale(model.cfg, training_steps) == pytest.approx(DEFAULT_SCALE)
    model.teardown("fit")


def test_target_entropy_scale_moves_linearly_then_stays() -> None:
    model = cartpole_sac(
        overrides=[
            "model.cfg.target_entropy_scale=0.8",
            "model.cfg.target_entropy_scale_end=0",
            "model.cfg.target_entropy_anneal_steps=100",
        ],
    )
    scales = [target_entropy_scale(model.cfg, training_steps) for training_steps in (0, 25, 100, 1000)]
    assert scales == pytest.approx([0.8, 0.6, 0, 0])
    model.teardown("fit")


@pytest.mark.parametrize("name", ["target_entropy_scale", "target_entropy_scale_end", "target_entropy_anneal_steps"])
def test_target_entropy_values_are_required(name: str) -> None:
    fields = RootModel(get_config(ConfigId.SAC_CARTPOLE).model.cfg).model_dump()
    del fields[name]
    with pytest.raises(ValidationError, match=f"{name}\\n"):
        SacConfigSchema[Any](**fields)
