from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp

from litrl.algo.unit_commitment.interface import ObjectiveResult

if TYPE_CHECKING:
    from litrl.algo.unit_commitment.interface import UnitCommitmentInput
    from litrl.algo.unit_commitment.variables import Variables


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
    @staticmethod
    def evaluate(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> ObjectiveResult:
        return ObjectiveResult(
            fuel_cost=float(_fuel_cost(variables, unit_commitment_input).value.sum()),
            startup_cost=float(_startup_cost(variables, unit_commitment_input).value.sum()),
            lost_load_cost=float(_lost_load_cost(variables, unit_commitment_input).value.sum()),
        )

    @staticmethod
    def minimize(variables: Variables, unit_commitment_input: UnitCommitmentInput) -> cp.Minimize:
        return cp.Minimize(
            cp.sum(_fuel_cost(variables, unit_commitment_input))
            + cp.sum(_startup_cost(variables, unit_commitment_input))
            + cp.sum(_lost_load_cost(variables, unit_commitment_input)),
        )
