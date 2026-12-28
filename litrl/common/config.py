from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from loguru import logger
from pydantic_settings import SettingsConfigDict

from litrl.schema.config import ConfigSchema

CONFIG_DIR = Path(__file__).parents[1].joinpath("config")  # shipped inside the package


class ConfigId(Enum):
    """A shipped config, by the name of its file in `litrl/config`."""

    SAC_CARTPOLE = "sac_cartpole"
    SAC_LUNAR_LANDER = "sac_lunar_lander"
    SAC_BREAKOUT = "sac_breakout"
    SAC_CONNECT_FOUR = "sac_connect_four"
    MASAC_CONNECT_FOUR = "masac_connect_four"
    ALPHAGO_CONNECT_FOUR = "alphago_connect_four"


def parse_overrides(overrides: list[str]) -> dict[str, Any]:
    """Turn `a.b=value` strings into the nested dict they set; each value is read as YAML."""
    parsed: dict[str, Any] = {}
    for override in overrides:
        dotted_key, separator, value = override.partition("=")
        if not separator:
            msg = f"Override '{override}' sets no value: write it as a.b=value"
            raise ValueError(msg)
        *parents, key = dotted_key.split(".")
        node = parsed
        for parent in parents:
            node = node.setdefault(parent, {})
        node[key] = yaml.safe_load(value)
    return parsed


def get_config(name: ConfigId, overrides: list[str] | None = None) -> ConfigSchema[Any]:
    """Read `litrl/config/<name>.yaml` and apply `a.b=value` overrides on top of it."""

    class Config(ConfigSchema[Any]):
        model_config = SettingsConfigDict(yaml_file=CONFIG_DIR.joinpath(f"{name.value}.yaml"))

    cfg = Config(**parse_overrides(overrides or []))
    logger.info(f"config is \n{yaml.safe_dump(cfg.model_dump(mode='json'))}")
    return cfg
