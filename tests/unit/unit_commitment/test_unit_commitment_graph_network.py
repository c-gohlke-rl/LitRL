import numpy as np
import pytest
import torch

from litrl.algo.unit_commitment.dataset import PlannedDay, random_day
from litrl.algo.unit_commitment.graph_network import N_NODE_FEATURES, Batch, GridNetwork, node_features
from litrl.algo.unit_commitment.train_graph_network import block_loss, evaluate, train
from litrl.env.unit_commitment import HORIZON

N_BLOCKS = 4


@pytest.fixture(scope="module")
def days() -> list[PlannedDay]:
    return [
        PlannedDay.plan(random_day(np.random.default_rng(seed), n_buses=n_buses), tolerance=0.01)
        for seed, n_buses in enumerate([5, 8, 6, 7])
    ]


def test_node_features_describe_every_bus(days: list[PlannedDay]) -> None:
    unit_commitment_input = days[0].unit_commitment_input

    features = node_features(unit_commitment_input)

    assert features.shape == (5, N_NODE_FEATURES)
    assert features[:, 2 * HORIZON].tolist() == unit_commitment_input.has_generator.tolist()
    # A bus without a generator has no generator to describe.
    assert not features[~unit_commitment_input.has_generator, 2 * HORIZON :].any()


def test_scores_of_a_grid_do_not_depend_on_the_grids_it_is_batched_with(days: list[PlannedDay]) -> None:
    torch.manual_seed(0)
    model = GridNetwork(hidden_size=16, n_layers=2, n_blocks=N_BLOCKS)
    alone = Batch.from_days(days[:1], N_BLOCKS)
    together = Batch.from_days(days, N_BLOCKS)

    scores_alone = model(alone.nodes, alone.capacity, alone.is_bus)
    scores_together = model(together.nodes, together.capacity, together.is_bus)

    assert scores_alone.shape == (1, 5, HORIZON, 1 + N_BLOCKS)
    assert scores_together.shape == (4, 8, HORIZON, 1 + N_BLOCKS)
    assert torch.allclose(scores_together[0, :5], scores_alone[0], atol=1e-5)


def test_training_lowers_the_loss_and_the_model_plans_a_larger_grid(days: list[PlannedDay]) -> None:
    torch.manual_seed(0)
    batch = Batch.from_days(days, N_BLOCKS)
    untrained = block_loss(GridNetwork(hidden_size=16, n_layers=2, n_blocks=N_BLOCKS), batch).item()

    model = train(
        days,
        hidden_size=16,
        n_layers=2,
        n_blocks=N_BLOCKS,
        n_epochs=30,
        batch_size=4,
        learning_rate=3e-3,
        seed=0,
    )

    assert block_loss(model, batch).item() < untrained
    larger = PlannedDay.plan(random_day(np.random.default_rng(10), n_buses=12), tolerance=0.01)
    results = evaluate(model, [larger], margin=0.0)
    # The plan serves the grid: its cost is finite and not below that of the solver's plan.
    assert 0 <= results["median cost above the solver, outputs from a linear program"] < np.inf
