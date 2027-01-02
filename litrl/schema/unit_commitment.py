from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, NonNegativeInt, PositiveFloat
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import GymId


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class LineSchema:
    sender: NonNegativeInt  # the bus a positive flow leaves; bus i holds generator i
    receiver: NonNegativeInt  # the bus a positive flow reaches; a negative flow goes from here to the sender
    capacity: PositiveFloat  # MW the line carries in either direction


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class UnitCommitmentEnvSchema:
    id: Literal[GymId.UNIT_COMMITMENT]  # noqa: A003
    lines: list[LineSchema]
    scenarios: str  # parquet file next to the config with the demand of each day the env plays
