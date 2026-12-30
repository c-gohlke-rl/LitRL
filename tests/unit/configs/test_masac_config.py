from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from litrl.common.config import CONFIG_DIR, ConfigId, get_config
from litrl.schema.config import ConfigSchema
from litrl.schema.model import ExpertIterationConfigSchema, MultiagentConfigSchema, SacConfigSchema

UPDATE_OPPONENT_SCORE = 0.5


def test_masac_config_is_accepted() -> None:
    cfg = get_config(ConfigId.MASAC_CONNECT_FOUR).model.cfg
    assert isinstance(cfg, MultiagentConfigSchema)
    assert cfg.update_opponent_score == UPDATE_OPPONENT_SCORE


def test_sac_config_has_the_sac_schema() -> None:
    cfg = get_config(ConfigId.SAC_CARTPOLE).model.cfg
    assert type(cfg) is SacConfigSchema


def test_expert_iteration_config_has_the_expert_iteration_schema() -> None:
    cfg = get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR).model.cfg
    assert isinstance(cfg, ExpertIterationConfigSchema)
    assert cfg.dataset is None


def test_sac_setting_is_rejected_for_expert_iteration() -> None:
    with pytest.raises(ValidationError):
        get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=["model.cfg.tau=0.005"])


@pytest.mark.parametrize("setting", ["gamma", "tau", "env_steps_per_training_step", "target_update_interval"])
def test_sac_setting_cannot_be_left_empty(setting: str) -> None:
    with pytest.raises(ValidationError):
        get_config(ConfigId.SAC_CARTPOLE, overrides=[f"model.cfg.{setting}=null"])


@pytest.mark.parametrize("steps", ["null", "0"])
def test_sac_needs_warm_start_steps(steps: str) -> None:
    with pytest.raises(ValidationError, match="warm_start_steps"):
        get_config(ConfigId.SAC_CARTPOLE, overrides=[f"model.cfg.warm_start_steps={steps}"])


@pytest.mark.parametrize("name", [ConfigId.SAC_CONNECT_FOUR, ConfigId.MASAC_CONNECT_FOUR])
def test_unknown_model_key_is_rejected(name: ConfigId) -> None:
    with pytest.raises(ValidationError):
        get_config(name, overrides=["model.cfg.not_a_setting=1"])


def test_typo_is_reported_once_for_the_schema_of_the_model_id() -> None:
    with pytest.raises(ValidationError) as raised:
        get_config(ConfigId.SAC_CARTPOLE, overrides=["model.cfg.lrr=1e-3"])
    assert [error["loc"] for error in raised.value.errors()] == [("model", "sac", "cfg", "lrr")]


@pytest.mark.parametrize(
    ("name", "model_id", "location"),
    [
        (ConfigId.MASAC_CONNECT_FOUR, "sac", ("model", "sac", "cfg", "update_opponent_score")),
        (ConfigId.SAC_CONNECT_FOUR, "masac", ("model", "masac", "cfg", "update_opponent_score")),
    ],
)
def test_model_id_must_match_its_config(name: ConfigId, model_id: str, location: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError) as raised:
        get_config(name, overrides=[f"model.id={model_id}"])
    assert [error["loc"] for error in raised.value.errors()] == [location]


def test_config_without_a_setting_of_its_model_is_rejected() -> None:
    written = yaml.safe_load(CONFIG_DIR.joinpath(f"{ConfigId.SAC_CARTPOLE.value}.yaml").read_text())
    del written["model"]["cfg"]["gamma"]
    with pytest.raises(ValidationError) as raised:
        ConfigSchema[Any](**written)
    assert [(error["type"], error["loc"]) for error in raised.value.errors()] == [
        ("missing", ("model", "sac", "cfg", "gamma")),
    ]
