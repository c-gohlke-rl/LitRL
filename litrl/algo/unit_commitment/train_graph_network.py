"""Train the graph network on planned days, and plan other days with it.

Run `python -m litrl.algo.unit_commitment.train_graph_network --help`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from torch import nn

from litrl.algo.unit_commitment.dataset import PlannedDay
from litrl.algo.unit_commitment.graph_network import Batch, GridNetwork
from litrl.algo.unit_commitment.merit_order import plan_by_merit_order
from litrl.algo.unit_commitment.unit_commitment import UnitCommitmentMILP


def load_days(folder: Path) -> list[PlannedDay]:
    return [PlannedDay.load(path) for path in sorted(folder.glob("day_*.npz"))]


def block_loss(model: GridNetwork, batch: Batch) -> torch.Tensor:
    """Cross-entropy between the scores and the share of each block that the plan uses, where there is a generator."""
    scores = model(batch.nodes, batch.capacity, batch.is_bus)
    loss = nn.functional.binary_cross_entropy_with_logits(scores, batch.block_fill, reduction="none")
    loss_of_generators: torch.Tensor = loss[batch.has_generator].mean()
    return loss_of_generators


def train(  # noqa: PLR0913  # each argument is a choice of the training
    days: list[PlannedDay],
    *,
    hidden_size: int,
    n_layers: int,
    n_blocks: int,
    n_epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> GridNetwork:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GridNetwork(hidden_size, n_layers, n_blocks)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    n_steps = n_epochs * int(np.ceil(len(days) / batch_size))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, total_steps=n_steps)
    for epoch in range(n_epochs):
        order = rng.permutation(len(days))
        losses = []
        for start in range(0, len(days), batch_size):
            batch = Batch.from_days([days[index] for index in order[start : start + batch_size]], n_blocks)
            optimizer.zero_grad()
            loss = block_loss(model, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        logger.info(f"Epoch {epoch + 1} of {n_epochs}: training loss {np.mean(losses):.4f}")
    return model.eval()


def evaluate(model: GridNetwork, days: list[PlannedDay], margin: float) -> dict[str, float]:
    """Plan the days by merit order on the scores of the model, and compare the plans with those of the solver."""
    decisions_right, cost_no_solver, cost_with_dispatch = [], [], []
    for day in days:
        unit_commitment_input = day.unit_commitment_input
        scores = model.score_blocks(unit_commitment_input)
        has_generator = unit_commitment_input.has_generator
        decisions_right.append(((scores[:, :, 0] > 0) == day.commitment)[:, has_generator].mean())
        commitment, output, _ = plan_by_merit_order(scores, unit_commitment_input, margin)
        cost_no_solver.append(UnitCommitmentMILP.cost_of_plan(unit_commitment_input, commitment, output))
        cost_with_dispatch.append(UnitCommitmentMILP.cost_of_plan(unit_commitment_input, commitment, output=None))
    solver_cost = np.array([day.objective_value for day in days])
    return {
        "on/off decisions right": float(np.mean(decisions_right)),
        "median cost above the solver, plan without solver": float(np.median(cost_no_solver / solver_cost - 1)),
        "median cost above the solver, outputs from a linear program": float(
            np.median(cost_with_dispatch / solver_cost - 1),
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-folder", type=Path, required=True, help="days from litrl.algo.unit_commitment.dataset")
    parser.add_argument("--test-folder", type=Path, required=True, nargs="+", help="one folder per size of grid")
    parser.add_argument("--model", type=Path, required=True, help="where the weights are saved")
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--n-layers", type=int, required=True)
    parser.add_argument("--n-blocks", type=int, required=True)
    parser.add_argument("--n-epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--margin", type=float, required=True, help="share of the load the plan produces on top of it")
    arguments = parser.parse_args()
    trained = train(
        load_days(arguments.train_folder),
        hidden_size=arguments.hidden_size,
        n_layers=arguments.n_layers,
        n_blocks=arguments.n_blocks,
        n_epochs=arguments.n_epochs,
        batch_size=arguments.batch_size,
        learning_rate=arguments.learning_rate,
        seed=arguments.seed,
    )
    torch.save(trained.state_dict(), arguments.model)
    for test_folder in arguments.test_folder:
        for name, value in evaluate(trained, load_days(test_folder), arguments.margin).items():
            logger.info(f"{test_folder.name}: {name} {value:.4f}")
