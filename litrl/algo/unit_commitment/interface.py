from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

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
    import numpy.typing as npt
    from typing_extensions import Self

    from litrl.algo.unit_commitment.objective import Costs
    from litrl.env.unit_commitment import UnitCommitment


@dataclass(frozen=True)
class Network:
    """The buses the generators and the demand sit at, and the lines between them.

    A line carries its susceptance times the difference between the voltage angles of its two buses.
    """

    generator_bus: npt.NDArray[np.int64]  # one entry per generator
    demand_share: npt.NDArray[np.float64]  # one entry per bus, the part of the demand at the bus
    line_from: npt.NDArray[np.int64]  # one entry per line, the bus a positive flow leaves
    line_to: npt.NDArray[np.int64]  # one entry per line, the bus a positive flow enters
    susceptance: npt.NDArray[np.float64]  # MW per radian, one entry per line
    capacity: npt.NDArray[np.float64]  # MW in either direction, one entry per line

    @property
    def n_buses(self) -> int:
        return len(self.demand_share)

    @property
    def generator_at_bus(self) -> npt.NDArray[np.float64]:
        """(generators, buses), 1 where the generator sits at the bus."""
        return np.eye(self.n_buses)[self.generator_bus]

    @property
    def adjacency_matrix(self) -> npt.NDArray[np.float64]:
        """(lines, buses), 1 at the bus a positive flow leaves and -1 at the bus it enters."""
        return np.eye(self.n_buses)[self.line_from] - np.eye(self.n_buses)[self.line_to]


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
    network: Network | None = None  # without one, every generator serves the demand directly

    @property
    def horizon(self) -> int:
        return len(self.demand)

    @property
    def n_generators(self) -> int:
        return len(self.min_output)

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
    line_flow: npt.NDArray[np.float64] | None  # (hours, lines), MW; None without a network
    costs: Costs
    objective_value: float  # $
