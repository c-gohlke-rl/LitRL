import os
from pathlib import Path

from huggingface_hub import snapshot_download
from pydantic import TypeAdapter

from litrl.common.hub_upload import MODEL_REPO_TYPE, RUN_LOGS
from litrl.common.load import published_dir
from litrl.common.mlflow import copy_run_to_store
from litrl.env.typing import GymId, PettingZooId
from litrl.model.typing import ModelId


def main(env_name: GymId | PettingZooId, model_name: ModelId, run_id: str, port: int) -> None:
    mlruns_path = f"{published_dir(env_name, model_name)}/{run_id}/{RUN_LOGS}"
    snapshot_path = Path(
        snapshot_download(
            repo_id=os.environ["HF_MODEL_REPO"],
            allow_patterns=f"{mlruns_path}*",
            repo_type=MODEL_REPO_TYPE,
        ),
    )
    copy_run_to_store(snapshot_path.joinpath(mlruns_path), Path("mlruns"), run_id)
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
