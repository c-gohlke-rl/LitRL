from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from litrl.env.unit_commitment import (
    HORIZON,
    LOST_LOAD_COST,
    MARGINAL_COST,
    MAX_OUTPUT,
    MIN_DOWN,
    MIN_OUTPUT,
    MIN_UP,
    NO_LOAD_COST,
    STARTUP_COST,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    from typing_extensions import Self

    from litrl.env.unit_commitment import UnitCommitment


@dataclass(frozen=True)
class UnitCommitmentInput:
    """The hours to plan and the generators to plan them with. Per-generator arrays have one entry per generator."""

    demand: npt.NDArray[np.float64]  # MW, one entry per hour
    hours_since_switch: npt.NDArray[np.int64]  # before the first hour: positive while on, negative while off
    min_output: npt.NDArray[np.float64]  # MW
    max_output: npt.NDArray[np.float64]  # MW
    marginal_cost: npt.NDArray[np.float64]  # $/MWh
    no_load_cost: npt.NDArray[np.float64]  # $ per hour on
    startup_cost: npt.NDArray[np.float64]  # $
    min_up: npt.NDArray[np.int64]  # hours
    min_down: npt.NDArray[np.int64]  # hours
    lost_load_cost: float  # $/MWh

    @property
    def horizon(self) -> int:
        return len(self.demand)

    @property
    def n_generators(self) -> int:
        return len(self.min_output)

    @property
    def running(self) -> npt.NDArray[np.bool_]:
        """Which generators are on before the first hour."""
        return self.hours_since_switch > 0

    @classmethod
    def from_env(cls: type[Self], env: UnitCommitment) -> Self:
        """Read the hours of the day that are left to play."""
        return cls(
            demand=env.demand[env.hour : HORIZON],
            hours_since_switch=env.hours_since_switch,
            min_output=MIN_OUTPUT,
            max_output=MAX_OUTPUT,
            marginal_cost=MARGINAL_COST,
            no_load_cost=NO_LOAD_COST,
            startup_cost=STARTUP_COST,
            min_up=MIN_UP,
            min_down=MIN_DOWN,
            lost_load_cost=LOST_LOAD_COST,
        )


@dataclass(frozen=True)
class ObjectiveResult:
    """The cost of the plan in $, by component."""

    fuel_cost: float
    startup_cost: float
    lost_load_cost: float


@dataclass(frozen=True)
class Results:
    commitment: npt.NDArray[np.bool_]  # (hours, generators), whether the generator is on
    output: npt.NDArray[np.float64]  # (hours, generators), MW
    lost_load: npt.NDArray[np.float64]  # (hours,), MW
    objectives: ObjectiveResult
    objective_value: float  # $
