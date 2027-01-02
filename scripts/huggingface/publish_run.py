"""Publish the best checkpoint of a local run to the model repository, for a run that did not upload itself.

HF_MODEL_REPO=c-gohlke/LitRL uv run python -m scripts.huggingface.publish_run --model Sac --run-id <run id>

The run's logs are uploaded too unless `--without-logs` is given, as for a run that is still training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from litrl.common.hub_upload import RunUploader, TrainingRun
from litrl.common.load import MODELS
from litrl.model.typing import ModelId

DEFAULT_SAVE_DIR = Path.home().joinpath("mlflow")
DEFAULT_EXPERIMENT = "0"


class ModelOnlyUploader(RunUploader):
    """Publishes the model and its video, and leaves the logs where they are."""

    def add_logs(self) -> None:
        return


def publish(log_dir: Path, model: ModelId, *, with_logs: bool) -> None:
    (checkpoint_path,) = log_dir.joinpath("checkpoints").glob("*.ckpt")
    # Memory-mapped: the configs and the score are read, the weights stay on disk.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)  # nosec B614
    (callback_state,) = checkpoint["callbacks"].values()
    uploader = (RunUploader if with_logs else ModelOnlyUploader)(
        TrainingRun(
            cfg=checkpoint["hyper_parameters"]["cfg"],
            env_cfg=checkpoint["hyper_parameters"]["env_cfg"],
            run_id=log_dir.name,
            model_identifier=MODELS[model].__name__,
            hub_version=MODELS[model].hub_version,
            log_dir=log_dir,
            mp4_dir=log_dir.joinpath("artifacts", "videos"),
        ),
        upload_model=True,
    )
    uploader.upload(str(checkpoint_path), float(callback_state["best_model_score"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=ModelId, choices=list(ModelId), help="e.g. Sac")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_SAVE_DIR, help="the MLflow store of the run")
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT, help="the MLflow experiment id of the run")
    parser.add_argument("--without-logs", action="store_true", help="publish the model and its video only")
    args = parser.parse_args()
    publish(args.save_dir.joinpath(args.experiment, args.run_id), args.model, with_logs=not args.without_logs)


if __name__ == "__main__":
    main()
