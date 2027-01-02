"""Play a unit commitment day with the MILP agent and log it to MLflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
from loguru import logger

from litrl.algo.unit_commitment.agent import MILPAgent
from litrl.env.typing import GymId
from litrl.env.unit_commitment import COST_COMPONENTS, GENERATORS, UnitCommitment

DAY_ARTIFACT = "unit_commitment/day.json"


def play_day(seed: int) -> UnitCommitment:
    env = UnitCommitment()
    env.reset(seed=seed)
    agent = MILPAgent()
    terminated = False
    while not terminated:
        _, _, terminated, _, _ = env.step(agent.get_action(env))
    return env


def log_day(env: UnitCommitment, seed: int, save_dir: Path) -> str:
    """Log the played day as a run of the MLflow store at `save_dir`, and return the id of the run."""
    mlflow.set_tracking_uri(str(save_dir))
    mlflow.set_experiment("Default")  # the experiment of the training runs, created in a store that has none
    with mlflow.start_run(tags={"env": GymId.UNIT_COMMITMENT.value, "agent": str(MILPAgent())}) as run:
        mlflow.log_param("seed", seed)
        mlflow.log_metric("cost/Total", env.costs.sum())
        for component, name in enumerate(COST_COMPONENTS):
            mlflow.log_metric(f"cost/{name}", env.costs[:, component].sum())
        mlflow.log_dict(
            {
                "generators": GENERATORS,
                "cost_components": COST_COMPONENTS,
                "demand": env.demand[: len(env.outputs)].tolist(),  # MW, one entry per hour
                "outputs": env.outputs.tolist(),  # MW, (hours, generators)
                "costs": env.costs.tolist(),  # $, (hours, cost components)
            },
            DAY_ARTIFACT,
        )
    run_id: str = run.info.run_id
    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int, help="the seed of the day's demand")
    parser.add_argument("--save-dir", required=True, type=Path, help="the MLflow store of the runs, e.g. ~/mlflow")
    args = parser.parse_args()

    run_id = log_day(play_day(args.seed), args.seed, args.save_dir.expanduser())
    logger.info(f"Logged the day as run {run_id}")
