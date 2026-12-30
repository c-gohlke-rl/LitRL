"""Generate MCTS datasets for Expert Iteration and upload them when a dataset repository is configured."""

import sys

from loguru import logger

from litrl.model.expert_iteration.gen_dataset import gen_dataset

N_DATASETS = 20
DATASET_STEPS = 10_000
DATASET_SIMULATIONS = 50
DATASET_EXPLORATION = 1.0

if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    for dataset in range(N_DATASETS):
        # A dataset uses its seed and the next one.
        gen_dataset(
            buffer_size=DATASET_STEPS,
            simulations=DATASET_SIMULATIONS,
            exploration_coef=DATASET_EXPLORATION,
            seed=2 * dataset,
        )
