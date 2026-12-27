from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import cvxpy as cp

from litrl.algo.unit_commitment.interface import ObjectiveResult

if TYPE_CHECKING:
    from litrl.algo.unit_commitment.interface import UnitCommitmentInput
    from litrl.algo.unit_commitment.variables import Variables

ObjectiveFunction = Callable[["Variables", "UnitCommitmentInput"], cp.Expression]


def _fuel_cost(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> cp.Expression:
    """Cost of running the generators: a fixed part per hour on and a part per MWh produced."""
    return variables.commitment @ unit_commitment_input.no_load_cost + (
        variables.output @ unit_commitment_input.marginal_cost
    )


def _startup_cost(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> cp.Expression:
    return variables.startup @ unit_commitment_input.startup_cost


def _lost_load_cost(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> cp.Expression:
    return unit_commitment_input.lost_load_cost * variables.lost_load


class Objectives:
    def __init__(self) -> None:
        self.objectives: dict[str, ObjectiveFunction] = {
            "fuel_cost": _fuel_cost,
            "startup_cost": _startup_cost,
            "lost_load_cost": _lost_load_cost,
        }

    def evaluate(self, variables: Variables, unit_commitment_input: UnitCommitmentInput) -> ObjectiveResult:
        return ObjectiveResult(
            **{
                name: float(objective(variables, unit_commitment_input).value.sum())
                for name, objective in self.objectives.items()
            },
        )

    def minimize(self, variables: Variables, unit_commitment_input: UnitCommitmentInput) -> cp.Minimize:
        return cp.Minimize(
            cp.sum([cp.sum(objective(variables, unit_commitment_input)) for objective in self.objectives.values()]),
        )
