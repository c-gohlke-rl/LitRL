"""A graph network that scores the blocks of a merit order, for a grid of any size."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from litrl.algo.unit_commitment.merit_order import block_fill, block_sizes
from litrl.env.unit_commitment import HORIZON, MARGINAL_COST, MAX_OUTPUT, MIN_DOWN, MIN_OUTPUT, MIN_UP, NO_LOAD_COST
from litrl.env.unit_commitment import STARTUP_COST as ENV_STARTUP_COST

if TYPE_CHECKING:
    import numpy.typing as npt
    from typing_extensions import Self

    from litrl.algo.unit_commitment.dataset import PlannedDay
    from litrl.algo.unit_commitment.interface import UnitCommitmentInput

DEMAND_SCALE = 100.0  # MW
CAPACITY_SCALE = 200.0  # MW
N_GENERATOR_FEATURES = 8
N_NODE_FEATURES = 2 * HORIZON + N_GENERATOR_FEATURES


def node_features(unit_commitment_input: UnitCommitmentInput) -> npt.NDArray[np.float32]:
    """Describe each bus: its demand per hour, the load of the grid per hour as a share of capacity, its generator.

    Every value is scaled by what it is in the env, so that it is of the order of one.
    """
    has_generator = unit_commitment_input.has_generator
    max_output = np.nan_to_num(unit_commitment_input.max_output)
    grid_load = unit_commitment_input.demand.sum(axis=1) / max_output.sum()
    generator = np.stack(
        [
            has_generator,
            unit_commitment_input.min_output / MIN_OUTPUT.max(),
            max_output / MAX_OUTPUT.max(),
            has_generator * unit_commitment_input.marginal_cost / MARGINAL_COST.max(),
            has_generator * unit_commitment_input.no_load_cost / NO_LOAD_COST.max(),
            has_generator * unit_commitment_input.startup_cost / ENV_STARTUP_COST.max(),
            has_generator * unit_commitment_input.min_up / MIN_UP.max(),
            has_generator * unit_commitment_input.min_down / MIN_DOWN.max(),
        ],
        axis=1,
    )
    features = [
        unit_commitment_input.demand.T / DEMAND_SCALE,
        np.tile(grid_load, (unit_commitment_input.n_generators, 1)),
        generator,
    ]
    return np.concatenate(features, axis=1).astype(np.float32)


@dataclass(frozen=True)
class Batch:
    """Days on grids of different sizes, padded to the largest."""

    nodes: torch.Tensor  # (days, buses, features)
    capacity: torch.Tensor  # (days, buses, buses), in units of `CAPACITY_SCALE`
    is_bus: torch.Tensor  # (days, buses), false for the buses that pad a smaller grid
    has_generator: torch.Tensor  # (days, buses)
    block_fill: torch.Tensor  # (days, buses, hours, blocks), the share of each block that the plan uses

    @classmethod
    def from_days(cls: type[Self], days: list[PlannedDay], n_blocks: int) -> Self:
        n_buses = max(day.unit_commitment_input.n_generators for day in days)
        nodes, capacity, is_bus, has_generator, fill = [], [], [], [], []
        for day in days:
            unit_commitment_input = day.unit_commitment_input
            network = unit_commitment_input.network
            if network is None:
                msg = "The graph network needs a network"
                raise ValueError(msg)
            padding = n_buses - network.n_buses
            used = block_fill(day.output, block_sizes(unit_commitment_input, n_blocks)).transpose(1, 0, 2)
            nodes.append(np.pad(node_features(unit_commitment_input), ((0, padding), (0, 0))))
            capacity.append(np.pad(network.capacity / CAPACITY_SCALE, ((0, padding), (0, padding))))
            is_bus.append(np.pad(np.ones(network.n_buses, dtype=np.bool_), (0, padding)))
            has_generator.append(np.pad(unit_commitment_input.has_generator, (0, padding)))
            fill.append(np.pad(used, ((0, padding), (0, 0), (0, 0))))
        return cls(
            nodes=torch.tensor(np.stack(nodes)),
            capacity=torch.tensor(np.stack(capacity), dtype=torch.float32),
            is_bus=torch.tensor(np.stack(is_bus)),
            has_generator=torch.tensor(np.stack(has_generator)),
            block_fill=torch.tensor(np.stack(fill), dtype=torch.float32),
        )


class GridNetwork(nn.Module):
    """Pass messages along the lines, with the same weights at every bus."""

    def __init__(self, hidden_size: int, n_layers: int, n_blocks: int) -> None:
        super().__init__()
        self.n_blocks = n_blocks
        self.encoder = nn.Sequential(
            nn.Linear(N_NODE_FEATURES, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.message = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden_size + 1, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size))
            for _ in range(n_layers)
        )
        self.update = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * hidden_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size))
            for _ in range(n_layers)
        )
        self.norm = nn.ModuleList(nn.LayerNorm(hidden_size) for _ in range(n_layers))
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, HORIZON * (1 + n_blocks)),
        )

    def forward(self, nodes: torch.Tensor, capacity: torch.Tensor, is_bus: torch.Tensor) -> torch.Tensor:
        """Score the blocks, (days, buses, hours, blocks). The arguments are those of a `Batch`."""
        hidden = self.encoder(nodes)
        has_line = (capacity > 0).unsqueeze(-1).float()
        n_buses = nodes.shape[1]
        n_real = is_bus.sum(dim=1, keepdim=True).clamp(min=1).unsqueeze(-1)
        for message, update, norm in zip(self.message, self.update, self.norm, strict=True):
            # What a bus sends over a line depends on the bus and on the capacity of the line.
            sender = hidden.unsqueeze(1).expand(-1, n_buses, -1, -1)
            received = (has_line * message(torch.cat([sender, capacity.unsqueeze(-1)], dim=-1))).sum(dim=2)
            # Every bus also sees the mean over the grid, which does not depend on the size of the grid.
            grid = (hidden * is_bus.unsqueeze(-1)).sum(dim=1, keepdim=True) / n_real
            hidden = norm(hidden + update(torch.cat([hidden, received, grid.expand_as(hidden)], dim=-1)))
        scores: torch.Tensor = self.decoder(hidden)
        return scores.reshape(nodes.shape[0], n_buses, HORIZON, 1 + self.n_blocks)

    def score_blocks(self, unit_commitment_input: UnitCommitmentInput) -> npt.NDArray[np.float64]:
        """Score the blocks of one day for `plan_by_merit_order`, (hours, generators, blocks)."""
        network = unit_commitment_input.network
        if network is None:
            msg = "The graph network needs a network"
            raise ValueError(msg)
        nodes = torch.tensor(node_features(unit_commitment_input)).unsqueeze(0)
        capacity = torch.tensor(network.capacity / CAPACITY_SCALE, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            scores = self(nodes, capacity, torch.ones(nodes.shape[:2], dtype=torch.bool))
        per_hour: npt.NDArray[np.float64] = scores[0].permute(1, 0, 2).numpy().astype(np.float64)
        return per_hour
