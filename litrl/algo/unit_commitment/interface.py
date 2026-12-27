from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from pydantic import ConfigDict, model_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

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
    from typing_extensions import Self

    from litrl.algo.unit_commitment.objective import Costs
    from litrl.env.unit_commitment import UnitCommitment


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Network:
    """The buses the generators and the demand sit at, and how much power the lines carry between them.

    Each bus has one generator, in the order of the generators. A bus that only demands or passes power on has nan
    as the maximum output of its generator.
    """

    demand_share: npt.NDArray[np.float64]  # one entry per bus, the part of the demand at the bus
    capacity: npt.NDArray[np.float64]  # (buses, buses), MW the row bus can send to the column bus

    @model_validator(mode="after")
    def validate_shapes(self) -> Self:
        if self.demand_share.ndim != 1 or self.capacity.shape != (self.n_buses, self.n_buses):
            msg = (
                f"'capacity' needs one row and one column per entry of 'demand_share', "
                f"got shapes {self.capacity.shape} and {self.demand_share.shape}"
            )
            raise ValueError(msg)
        return self

    @property
    def n_buses(self) -> int:
        return len(self.demand_share)


@dataclass(frozen=True)
class UnitCommitmentInput:
    """The hours to plan and the generators to plan them with. Per-generator arrays have one entry per generator."""

    demand: npt.NDArray[np.float64]  # MW, one entry per hour
    hours_since_switch: npt.NDArray[np.int64]  # before the first hour: positive while on, negative while off
    min_output: npt.NDArray[np.float64]  # MW
    max_output: npt.NDArray[np.float64]  # MW, nan where there is no generator: it stays off
    marginal_cost: npt.NDArray[np.float64]  # $/MWh
    no_load_cost: npt.NDArray[np.float64]  # $ per hour on
    startup_cost: npt.NDArray[np.float64]  # $
    min_up: npt.NDArray[np.int64]  # hours
    min_down: npt.NDArray[np.int64]  # hours
    lost_load_cost: float  # $/MWh
    network: Network | None = None  # without one, every generator serves the demand directly

    @property
    def horizon(self) -> int:
        return len(self.demand)

    @property
    def n_generators(self) -> int:
        return len(self.min_output)

    @property
    def has_generator(self) -> npt.NDArray[np.bool_]:
        return ~np.isnan(self.max_output)

    @property
    def n_buses(self) -> int:
        return 1 if self.network is None else self.network.n_buses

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
class Results:
    commitment: npt.NDArray[np.bool_]  # (hours, generators), whether the generator is on
    output: npt.NDArray[np.float64]  # (hours, generators), MW
    lost_load: npt.NDArray[np.float64]  # MW: (hours,), or (hours, buses) with a network
    # (hours, buses, buses), MW the row bus sends to the column bus, net of what comes back; None without a network
    line_flow: npt.NDArray[np.float64] | None
    # $/MWh, what one more MW demanded costs while the generators stay on or off as planned: (hours,), or
    # (hours, buses) with a network
    marginal_cost: npt.NDArray[np.float64]
    costs: Costs
    objective_value: float  # $
