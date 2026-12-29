from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Dict, Generic, Literal, Union

from pydantic import ConfigDict, Field, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, YamlConfigSettingsSource

from litrl.env.typing import EnvType
from litrl.model.typing import ConfigModelId  # noqa: TCH001
from litrl.schema.env import EnvSchema  # noqa: TCH001
from litrl.schema.model import AlphaGoConfigSchema, MultiagentConfigSchema, SacConfigSchema  # noqa: TCH001
from litrl.schema.trainer import TrainerSchema  # noqa: TCH001

if TYPE_CHECKING:
    from typing_extensions import Self


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class SacModelSchema(Generic[EnvType]):
    id: Literal[ConfigModelId.SAC]  # noqa: A003
    cfg: SacConfigSchema[EnvType]


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class MaSacModelSchema(Generic[EnvType]):
    id: Literal[ConfigModelId.MASAC]  # noqa: A003
    cfg: MultiagentConfigSchema[EnvType]


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class AlphaGoModelSchema(Generic[EnvType]):
    id: Literal[ConfigModelId.ALPHAGO]  # noqa: A003
    cfg: AlphaGoConfigSchema[EnvType]


# The `id` names the model and with it the schema that `cfg` is read with.
ModelSchema = Annotated[
    Union[SacModelSchema[EnvType], MaSacModelSchema[EnvType], AlphaGoModelSchema[EnvType]],
    Field(discriminator="id"),
]


class ConfigSchema(BaseSettings, Generic[EnvType]):
    model_config = SettingsConfigDict(extra="forbid")

    env: EnvSchema
    model: ModelSchema[EnvType]
    trainer: TrainerSchema
    # MLflow tags of the run, next to its model and env. MLflow stores text: a number becomes its text.
    tags: Dict[str, Annotated[str, Field(coerce_numbers_to_str=True)]]  # noqa: UP006
    load_path: str | None

    @classmethod
    def settings_customise_sources(  # noqa: PLR0913
        cls: type[Self],
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Read the YAML file of `model_config`, then the keyword arguments on top of it."""
        del env_settings, dotenv_settings, file_secret_settings
        return init_settings, YamlConfigSettingsSource(settings_cls)

    @field_validator("tags")
    @classmethod
    def keep_run_tags(cls: type[Self], tags: Dict[str, str]) -> Dict[str, str]:  # noqa: UP006
        """Refuse the tags that name the run's model and env: `load_path: latest` finds earlier runs by them."""
        for tag in ("model", "env"):
            if tag in tags:
                msg = f"Tag '{tag}' is set from {tag}.id and cannot be given in 'tags'"
                raise ValueError(msg)
        return tags

    @field_validator("load_path")
    @classmethod
    def ensure_exists(cls: type[Self], load_path: str | None = None) -> str | None:
        if not (load_path is None or load_path == "latest" or Path(load_path).exists()):
            msg: str = f"Path {load_path} does not exist"
            raise ValueError(msg)
        return load_path
