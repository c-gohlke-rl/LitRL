from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cvxpy as cp

if TYPE_CHECKING:
    from typing_extensions import Self

    from litrl.algo.unit_commitment.interface import UnitCommitmentInput


@dataclass
class Variables:
    commitment: cp.Variable  # whether the generator is on
    startup: cp.Variable  # whether the generator switches on at the start of the hour
    shutdown: cp.Variable  # whether the generator switches off at the start of the hour
    output: cp.Variable  # MW
    lost_load: cp.Variable  # MW, per bus with a network
    line_flow: cp.Variable  # MW the row bus sends to the column bus; only a network constrains it

    @classmethod
    def from_unit_commitment_input(
        cls: type[Self],
        unit_commitment_input: UnitCommitmentInput,
        *,
        boolean: bool,
    ) -> Self:
        """Make the variables of the plan. With `boolean` off, the on/off variables take any value."""
        shape = (unit_commitment_input.horizon, unit_commitment_input.n_generators)
        bus_shape = (unit_commitment_input.horizon, unit_commitment_input.n_buses)
        return cls(
            commitment=cp.Variable(shape, boolean=boolean, name="commitment"),
            startup=cp.Variable(shape, boolean=boolean, name="startup"),
            shutdown=cp.Variable(shape, boolean=boolean, name="shutdown"),
            output=cp.Variable(shape, nonneg=True, name="output"),
            lost_load=cp.Variable(
                unit_commitment_input.horizon if unit_commitment_input.network is None else bus_shape,
                nonneg=True,
                name="lost_load",
            ),
            line_flow=cp.Variable((*bus_shape, unit_commitment_input.n_buses), nonneg=True, name="line_flow"),
        )
