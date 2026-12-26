import os
import shutil
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download
from loguru import logger
from pydantic import TypeAdapter

from litrl.common.huggingface import MODEL_REPO_TYPE
from litrl.env.typing import GymId, PettingZooId
from litrl.model.typing import ModelId


def main(env_name: GymId | PettingZooId, model_name: ModelId, run_id: str, port: int) -> None:
    experiment_id = "0"
    mlruns_path = f"models/{env_name.value}/{model_name.value}/{run_id}/mlruns"
    local_path = Path("mlruns")
    experiment_path = local_path.joinpath(experiment_id)
    snapshot_path = Path(
        snapshot_download(
            repo_id=os.environ["HF_MODEL_REPO"],
            allow_patterns=f"{mlruns_path}*",
            repo_type=MODEL_REPO_TYPE,
        ),
    )
    local_run_path = experiment_path.joinpath(run_id)
    if not local_run_path.exists():
        shutil.copytree(
            src=str(snapshot_path.joinpath(mlruns_path)),
            dst=str(local_run_path),
        )
    else:
        msg = f"File {local_run_path} already there"
        logger.warning(msg)

    experiment_meta_path = experiment_path.joinpath("meta.yaml")
    if not experiment_meta_path.exists():
        experiment_metadata = {  # TODO less hardcoded
            "artifact_location": experiment_path.absolute().as_uri(),
            "creation_time": 1707040606940,
            "experiment_id": experiment_id,
            "last_update_time": 1707040606940,
            "lifecycle_stage": "active",
            "name": "Default",
        }
        with experiment_meta_path.open("w") as f:
            yaml.dump(experiment_metadata, f, default_flow_style=False)
    os.system(f"mlflow ui --port {port}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env",
        required=True,
        type=TypeAdapter(GymId | PettingZooId).validate_python,
        help="the env's folder in the model repository, e.g. CartPole-v1",
    )
    parser.add_argument("--model", required=True, type=ModelId, metavar="|".join(model.value for model in ModelId))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--port", required=True, type=int, help="the port of the MLflow UI, e.g. 5001")
    args = parser.parse_args()

    main(args.env, args.model, args.run_id, args.port)
