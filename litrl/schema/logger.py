from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ConfigDict, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

if TYPE_CHECKING:
    from typing_extensions import Self


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class LoggerSchema:
    """Settings of the `LitRLLogger`."""

    save_dir: str

    @field_validator("save_dir")
    @classmethod
    def expand_home(cls: type[Self], save_dir: str) -> str:
        return str(Path(save_dir).expanduser()) if save_dir.startswith("~") else save_dir

    @field_validator("save_dir")
    @classmethod
    def reject_uri(cls: type[Self], save_dir: str) -> str:
        if "://" in save_dir:
            msg = f"save_dir is the directory of the MLflow store, not a URI: {save_dir}"
            raise ValueError(msg)
        return save_dir
