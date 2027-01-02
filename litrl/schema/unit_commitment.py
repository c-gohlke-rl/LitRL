from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import GymId


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class GeneratorSchema:
    name: str
    min_output: PositiveFloat  # MW, the least the generator produces while it runs
    max_output: PositiveFloat  # MW
    marginal_cost: NonNegativeFloat  # $/MWh
    no_load_cost: NonNegativeFloat  # $ per hour on
    startup_cost: NonNegativeFloat  # $
    min_up: PositiveInt  # hours the generator stays on once started
    min_down: PositiveInt  # hours the generator stays off once stopped


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class LineSchema:
    sender: NonNegativeInt  # the bus a positive flow leaves; bus i holds generator i
    receiver: NonNegativeInt  # the bus a positive flow reaches; a negative flow goes from here to the sender
    capacity: PositiveFloat  # MW the line carries in either direction


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class UnitCommitmentEnvSchema:
    id: Literal[GymId.UNIT_COMMITMENT, GymId.UNIT_COMMITMENT_10_BUSES]  # noqa: A003
    generators: list[GeneratorSchema]  # generator i sits at bus i
    lines: list[LineSchema]
    scenarios: str  # parquet file next to the config with the demand of each day the env plays
