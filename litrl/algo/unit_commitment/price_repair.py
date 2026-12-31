"""Improve an on/off plan with the prices of power that its dispatch gives.

With the on/off plan fixed, each hour is a least-cost routing of power over the lines: a sparse linear program.
Its dual values are the price of power at each bus of that hour. `repair_by_price` first moves many
generators at once: where load is lost, the idle generators that would earn the most at those prices are switched
on; where none is lost, the runs that lose money are switched off. `search_by_price` then tries single changes,
and `handover_by_price` changes on two generators at once. A move is kept when the cost of the day falls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import highspy
import numpy as np
import scipy.sparse as sp

from litrl.algo.unit_commitment.merit_order import repair_minimum_times, runs

if TYPE_CHECKING:
    import numpy.typing as npt

    from litrl.algo.unit_commitment.interface import UnitCommitmentInput

_NO_LOST_LOAD = 1e-6  # MW
_SAME_PRICE = 1e-6  # $/MWh
# A run is not switched off when its generator sets the price in this share of its hours: the price is then its
# own cost, the run looks like a loss, and without it the price rises.
_PRICE_SETTER_SHARE = 0.5


@dataclass(frozen=True)
class Dispatch:
    """The cheapest way to run an on/off plan."""

    cost: float  # $ of the day: fuel, startups and lost load
    output: npt.NDArray[np.float64]  # MW, (hours, generators)
    lost_load: npt.NDArray[np.float64]  # MW, (hours, buses)
    price: npt.NDArray[np.float64]  # $/MWh of one more MW of demand, (hours, buses)


class Dispatcher:
    """The dispatch of a grid, one linear program per hour, each kept in HiGHS.

    With the on/off plan fixed the hours do not depend on each other. A new plan changes the bounds of the hours
    where it differs from the last one, and only those are solved again, from where their last solve ended.
    """

    def __init__(self, unit_commitment_input: UnitCommitmentInput) -> None:
        network = unit_commitment_input.network
        if network is None:
            msg = "dispatch needs a network"
            raise ValueError(msg)
        self._input = unit_commitment_input
        demand = unit_commitment_input.demand
        n_hours, self._n_buses = demand.shape
        senders, receivers = np.nonzero(network.capacity)
        self._n_lines = len(senders)
        line = np.arange(self._n_lines)
        shape = (self._n_buses, self._n_lines)
        leaving = sp.csr_matrix((np.ones(self._n_lines), (senders, line)), shape=shape) - sp.csr_matrix(
            (np.ones(self._n_lines), (receivers, line)),
            shape=shape,
        )
        # The variables of an hour are the output per bus, the flow per direction of each line and the lost load
        # per bus, with demand - output + leaving - lost load <= 0 at each bus.
        matrix = sp.hstack([-sp.identity(self._n_buses), leaving, -sp.identity(self._n_buses)], format="csc")
        cost = np.concatenate(
            [
                np.nan_to_num(unit_commitment_input.marginal_cost),
                np.zeros(self._n_lines),
                np.full(self._n_buses, unit_commitment_input.lost_load_cost),
            ],
        )
        self._solvers = []
        for hour in range(n_hours):
            model = highspy.HighsLp()
            model.num_col_, model.num_row_ = matrix.shape[1], matrix.shape[0]
            model.col_cost_ = cost
            model.col_lower_ = np.zeros(matrix.shape[1])
            model.col_upper_ = np.concatenate(
                [np.zeros(self._n_buses), network.capacity[senders, receivers], demand[hour]],
            )
            model.row_lower_ = np.full(matrix.shape[0], -highspy.kHighsInf)
            model.row_upper_ = -demand[hour]
            model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
            model.a_matrix_.start_, model.a_matrix_.index_, model.a_matrix_.value_ = (
                matrix.indptr,
                matrix.indices,
                matrix.data,
            )
            solver = highspy.Highs()
            solver.setOptionValue("output_flag", False)  # noqa: FBT003
            solver.passModel(model)
            self._solvers.append(solver)
        self._output_columns = np.arange(self._n_buses, dtype=np.int32)
        self._solved: npt.NDArray[np.bool_] | None = None  # the plan the solvers hold
        self._hour_cost = np.zeros(n_hours)
        self._output = np.zeros(demand.shape)
        self._lost_load = np.zeros(demand.shape)
        self._price = np.zeros(demand.shape)
        self.n_dispatches = 0
        self.n_hours_solved = 0

    def dispatch(self, commitment: npt.NDArray[np.bool_]) -> Dispatch:
        """Choose the outputs of the generators that are on and route the power."""
        is_on = commitment.astype(np.float64)
        max_output = np.nan_to_num(self._input.max_output)
        changed = (
            np.arange(len(commitment))
            if self._solved is None
            else np.flatnonzero((commitment != self._solved).any(axis=1))
        )
        for hour in changed:
            solver = self._solvers[hour]
            solver.changeColsBounds(
                self._n_buses,
                self._output_columns,
                is_on[hour] * self._input.min_output,
                is_on[hour] * max_output,
            )
            solver.run()
            solution = solver.getSolution()
            values = np.asarray(solution.col_value)
            self._hour_cost[hour] = solver.getObjectiveValue()
            self._output[hour] = values[: self._n_buses]
            self._lost_load[hour] = values[self._n_buses + self._n_lines :]
            self._price[hour] = -np.asarray(solution.row_dual)
        self._solved = commitment.copy()
        self.n_dispatches += 1
        self.n_hours_solved += len(changed)
        started = np.maximum(np.diff(is_on, axis=0, prepend=self._input.running[np.newaxis, :].astype(np.float64)), 0.0)
        fixed_cost = (is_on * np.nan_to_num(self._input.no_load_cost)[np.newaxis, :]).sum() + (
            started * np.nan_to_num(self._input.startup_cost)[np.newaxis, :]
        ).sum()
        return Dispatch(
            cost=float(self._hour_cost.sum() + fixed_cost),
            output=self._output.copy(),
            lost_load=self._lost_load.copy(),
            price=self._price.copy(),
        )


def dispatch(unit_commitment_input: UnitCommitmentInput, commitment: npt.NDArray[np.bool_]) -> Dispatch:
    """Choose the outputs of the generators that are on and route the power, for a grid with a network."""
    return Dispatcher(unit_commitment_input).dispatch(commitment)


def repair_from_state(
    commitment: npt.NDArray[np.bool_],
    unit_commitment_input: UnitCommitmentInput,
) -> tuple[npt.NDArray[np.bool_], int]:
    """Make the plan respect the minimum up and down times, counting the hours before the day.

    A generator that stopped less than its minimum down time ago stays off until that time has passed. The hours a
    generator has been on are put before the plan, so that a run that began before the day lasts its minimum up
    time and a stop that is too short is closed. Also return the number of runs changed.
    """
    since = unit_commitment_input.hours_since_switch
    hours = np.arange(len(commitment))[:, np.newaxis]
    held_off = ~unit_commitment_input.running[np.newaxis, :] & (hours < unit_commitment_input.min_down + since)
    n_before = int(unit_commitment_input.min_up.max())
    hours_ago = np.arange(n_before, 0, -1)[:, np.newaxis]
    was_on = unit_commitment_input.has_generator[np.newaxis, :] & (hours_ago <= since)
    repaired, n_changed = repair_minimum_times(
        np.concatenate([was_on, commitment & ~held_off]),
        unit_commitment_input.min_up,
        unit_commitment_input.min_down,
    )
    return repaired[n_before:], n_changed


def hourly_profit(
    unit_commitment_input: UnitCommitmentInput,
    price: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """$ each generator would earn per hour at these prices if it ran, (hours, generators); -inf without one."""
    max_output = np.nan_to_num(unit_commitment_input.max_output)
    spread = price - np.nan_to_num(unit_commitment_input.marginal_cost)[np.newaxis, :]
    profit = (
        np.maximum(spread, 0.0) * (max_output - unit_commitment_input.min_output)[np.newaxis, :]
        + spread * unit_commitment_input.min_output[np.newaxis, :]
        - np.nan_to_num(unit_commitment_input.no_load_cost)[np.newaxis, :]
    )
    return np.where(np.isnan(unit_commitment_input.max_output)[np.newaxis, :], -np.inf, profit)


def _switch_on(
    unit_commitment_input: UnitCommitmentInput,
    commitment: npt.NDArray[np.bool_],
    plan: Dispatch,
    share_of_lost_load: float,
) -> npt.NDArray[np.bool_]:
    """In each hour that loses load, switch on the idle generators that would earn the most."""
    candidate = commitment.copy()
    profit = hourly_profit(unit_commitment_input, plan.price)
    max_output = np.nan_to_num(unit_commitment_input.max_output)
    for hour in np.flatnonzero(plan.lost_load.sum(axis=1) > _NO_LOST_LOAD):
        idle = np.where(candidate[hour], -np.inf, profit[hour])
        order = np.argsort(-idle)
        order = order[np.isfinite(idle[order])]
        covered_before = np.cumsum(max_output[order]) - max_output[order]
        candidate[hour, order[covered_before < share_of_lost_load * plan.lost_load[hour].sum()]] = True
    return candidate


def _losing_runs(
    unit_commitment_input: UnitCommitmentInput,
    commitment: npt.NDArray[np.bool_],
    plan: Dispatch,
) -> list[tuple[float, int, int, int]]:
    """($ earned, generator, start, end) of each run that loses money at the plan's prices, the worst first."""
    profit = hourly_profit(unit_commitment_input, plan.price)
    startup_cost = np.nan_to_num(unit_commitment_input.startup_cost)
    losing = []
    for generator in np.flatnonzero(commitment.any(axis=0)):
        for start, end, is_on in runs(commitment[:, generator]):
            if not is_on or (start == 0 and unit_commitment_input.running[generator]):
                continue
            earned = float(profit[start:end, generator].sum() - startup_cost[generator])
            if earned < 0:
                losing.append((earned, int(generator), start, end))
    return sorted(losing)


def repair_by_price(
    unit_commitment_input: UnitCommitmentInput,
    dispatcher: Dispatcher,
    commitment: npt.NDArray[np.bool_],
    *,
    max_dispatches: int,
    share_of_lost_load: float,
) -> tuple[npt.NDArray[np.bool_], Dispatch]:
    """Improve the on/off plan with moves on many generators at once. Return it and its dispatch.

    A move that switches generators on covers `share_of_lost_load` of the load lost in each hour. A move that
    switches runs off takes a quarter of the losing runs, then fewer after one is rejected. It stops at the first
    move that does not lower the cost, or after `max_dispatches`.
    """
    plan = dispatcher.dispatch(commitment)
    share_of_runs = 0.25
    for _ in range(max_dispatches - 1):
        is_adding = plan.lost_load.sum() > _NO_LOST_LOAD
        n_runs = 0
        if is_adding:
            candidate = _switch_on(unit_commitment_input, commitment, plan, share_of_lost_load)
        else:
            losing = _losing_runs(unit_commitment_input, commitment, plan)
            if len(losing) == 0:
                break
            n_runs = max(1, int(len(losing) * share_of_runs))
            candidate = commitment.copy()
            for _, generator, start, end in losing[:n_runs]:
                candidate[start:end, generator] = False
        candidate, _ = repair_from_state(candidate, unit_commitment_input)
        if np.array_equal(candidate, commitment):
            break
        candidate_plan = dispatcher.dispatch(candidate)
        if candidate_plan.cost < plan.cost:
            commitment, plan = candidate, candidate_plan
        elif is_adding or n_runs == 1:
            break
        else:
            share_of_runs /= 4
    return commitment, plan


def _single_moves(
    unit_commitment_input: UnitCommitmentInput,
    commitment: npt.NDArray[np.bool_],
    plan: Dispatch,
) -> list[tuple[float, int, int, int, bool]]:
    """($ expected, generator, start, end, new state) of the changes that pay at the plan's prices, the best first.

    A change switches a whole run off, or switches an idle generator on for the stretch that would earn the most.
    Runs of a generator that mostly sets the price itself are left alone.
    """
    profit = hourly_profit(unit_commitment_input, plan.price)
    startup_cost = np.nan_to_num(unit_commitment_input.startup_cost)
    sets_price = np.abs(plan.price - np.nan_to_num(unit_commitment_input.marginal_cost)[np.newaxis, :]) < _SAME_PRICE
    found = []
    for generator in np.flatnonzero(~np.isnan(unit_commitment_input.max_output)):
        for start, end, is_on in runs(commitment[:, generator]):
            earned = profit[start:end, generator]
            if is_on:
                is_free = start > 0 or not unit_commitment_input.running[generator]
                if is_free and sets_price[start:end, generator].mean() < _PRICE_SETTER_SHARE:
                    found.append((float(startup_cost[generator] - earned.sum()), int(generator), start, end, False))
                continue
            best, best_start, best_end, current, current_start = -np.inf, start, start, 0.0, start
            for hour, value in enumerate(earned, start=start):
                if current <= 0:
                    current, current_start = 0.0, hour
                current += value
                if current > best:
                    best, best_start, best_end = current, current_start, hour + 1
            found.append((float(best - startup_cost[generator]), int(generator), best_start, best_end, True))
    return sorted((move for move in found if move[0] > 0), reverse=True)


def search_by_price(
    unit_commitment_input: UnitCommitmentInput,
    dispatcher: Dispatcher,
    commitment: npt.NDArray[np.bool_],
    *,
    max_dispatches: int,
) -> tuple[npt.NDArray[np.bool_], Dispatch]:
    """Improve the on/off plan one change at a time until none pays. Return it and its dispatch.

    The changes that would pay at the current prices are tried from the most promising down. One that lowers the
    cost is kept and the prices are taken again; one that does not is never tried again.
    """
    plan = dispatcher.dispatch(commitment)
    rejected: set[tuple[int, int, int, bool]] = set()
    n_left = max_dispatches - 1
    improved = True
    while improved and n_left > 0:
        improved = False
        for _, generator, start, end, state in _single_moves(unit_commitment_input, commitment, plan):
            if (generator, start, end, state) in rejected or n_left == 0:
                continue
            rejected.add((generator, start, end, state))
            candidate = commitment.copy()
            candidate[start:end, generator] = state
            candidate, _ = repair_from_state(candidate, unit_commitment_input)
            if np.array_equal(candidate, commitment):
                continue
            candidate_plan = dispatcher.dispatch(candidate)
            n_left -= 1
            if candidate_plan.cost < plan.cost:
                commitment, plan, improved = candidate, candidate_plan, True
                break
    return commitment, plan


_STRETCHES = (2, 4, 8)  # hours of an idle period that a handover fills from the side where a run touches it


def _stretches(start: int, end: int, horizon: int, min_up: int) -> list[tuple[int, int]]:
    """Parts of an idle period [start, end) that its generator could run.

    The whole of it, or a few hours next to the run before or after it, which they extend.
    """
    found = set()
    if end - start >= min_up:
        found.add((start, end))
    if start > 0:
        found |= {(start, min(start + length, end)) for length in _STRETCHES}
    if end < horizon:
        found |= {(max(end - length, start), end) for length in _STRETCHES}
    return sorted(found)


def _handovers(
    unit_commitment_input: UnitCommitmentInput,
    commitment: npt.NDArray[np.bool_],
    plan: Dispatch,
    n_givers: int,
) -> list[tuple[float, int, int, int, int, int, int]]:
    """($ expected, taker, start, end, giver, start, end) of the handovers that pay at the plan's prices, best first.

    An idle generator runs a stretch and a costlier one stops there.

    The giver is on during the stretch and gives up the part of its run inside it, when that part is at an end of
    the run and what is left respects its minimum up time. The costliest `n_givers` are kept for each stretch.
    """
    profit = hourly_profit(unit_commitment_input, plan.price)
    marginal_cost = np.nan_to_num(unit_commitment_input.marginal_cost)
    horizon = len(commitment)
    has_generator = np.flatnonzero(~np.isnan(unit_commitment_input.max_output))
    on_runs = [
        (int(generator), start, end)
        for generator in has_generator
        for start, end, is_on in runs(commitment[:, generator])
        if is_on and (start > 0 or not unit_commitment_input.running[generator])
    ]
    found = []
    for taker in has_generator:
        for idle_start, idle_end, is_on in runs(commitment[:, taker]):
            if is_on:
                continue
            for start, end in _stretches(idle_start, idle_end, horizon, int(unit_commitment_input.min_up[taker])):
                costlier = [
                    run
                    for run in on_runs
                    if run[1] < end and run[2] > start and marginal_cost[run[0]] > marginal_cost[taker]
                ]
                givers = sorted(costlier, key=lambda run: -marginal_cost[run[0]])
                for giver, run_start, run_end in givers[:n_givers]:
                    cut_start, cut_end = max(run_start, start), min(run_end, end)
                    hours_left = (run_end - run_start) - (cut_end - cut_start)
                    is_inside = cut_start > run_start and cut_end < run_end
                    if is_inside or 0 < hours_left < unit_commitment_input.min_up[giver]:
                        continue
                    expected = float(profit[start:end, taker].sum() - profit[cut_start:cut_end, giver].sum())
                    found.append((expected, int(taker), start, end, giver, cut_start, cut_end))
    return sorted((move for move in found if move[0] > 0), reverse=True)


def handover_by_price(
    unit_commitment_input: UnitCommitmentInput,
    dispatcher: Dispatcher,
    commitment: npt.NDArray[np.bool_],
    *,
    n_givers: int,
    max_candidates: int,
) -> tuple[npt.NDArray[np.bool_], Dispatch]:
    """Improve the on/off plan with changes on two generators at once. Return it and its dispatch.

    A cheaper idle generator runs a stretch while a costlier one gives up its hours there. Neither half pays
    alone when both at their minimum output produce more than is needed. The handovers that would pay at the plan's
    prices are tried, the most promising first, and the list is made again at the new prices after one is kept.
    The search ends when `max_candidates` of them in a row are rejected.
    """
    plan = dispatcher.dispatch(commitment)
    rejected: set[tuple[int, int, int, int, int, int]] = set()
    improved = True
    while improved:
        improved = False
        untried = [
            move for move in _handovers(unit_commitment_input, commitment, plan, n_givers) if move[1:] not in rejected
        ]
        for _, taker, start, end, giver, cut_start, cut_end in untried[:max_candidates]:
            rejected.add((taker, start, end, giver, cut_start, cut_end))
            candidate = commitment.copy()
            candidate[start:end, taker] = True
            candidate[cut_start:cut_end, giver] = False
            candidate, _ = repair_from_state(candidate, unit_commitment_input)
            if np.array_equal(candidate, commitment):
                continue
            candidate_plan = dispatcher.dispatch(candidate)
            if candidate_plan.cost < plan.cost:
                commitment, plan, improved = candidate, candidate_plan, True
                break
    return commitment, plan
