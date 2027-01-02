from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, NonNegativeInt, PositiveFloat
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import GymId


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class LineSchema:
    buses: tuple[NonNegativeInt, NonNegativeInt]  # the two buses the line joins; bus i holds generator i
    capacity: PositiveFloat  # MW the line carries in either direction


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class UnitCommitmentEnvSchema:
    id: Literal[GymId.UNIT_COMMITMENT]  # noqa: A003
    lines: list[LineSchema]
