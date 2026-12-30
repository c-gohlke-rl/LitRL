from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError
from loguru import logger
from pydantic import TypeAdapter

from litrl.common.hub_upload import DEFAULT_MODEL_REPO, MODEL_REPO_TYPE, RUN_VIDEO
from litrl.common.load import NoPublishedRunError, best_run_id, published_dir, published_scores
from litrl.env.typing import GymId, PettingZooId
from litrl.model.typing import ModelId


class NoVideoError(Exception):
    """Says why an environment of the model repo has no video to show."""


def get_mp4_paths(environments: list[str]) -> dict[str, Path]:
    """Map each environment to the video of its best run, leaving out the environments that have none."""
    mp4_paths: dict[str, Path] = {}
    for env in environments:
        try:
            mp4_paths[env] = get_best(env)
        except NoVideoError as reason:  # noqa: PERF203 (a handful of environments, each one a download)
            logger.warning(f"Skipping models/{env}: {reason}")
    return mp4_paths


def get_best(env: str) -> Path:
    """Fetch the video of the best run on the environment, among the runs that this version can load."""
    env_id = TypeAdapter(GymId | PettingZooId).validate_python(env)  # the env is a folder name
    best_scores: dict[ModelId, float] = {}
    for model in ModelId:
        try:
            best_scores[model] = max(published_scores(env_id, model).values())
        except (EntryNotFoundError, NoPublishedRunError):  # noqa: PERF203 (a handful of models, each one a download)
            continue
    if not best_scores:
        msg = "none of its models has a run that this version can load"
        raise NoVideoError(msg)
    best_model = max(best_scores, key=lambda model: best_scores[model])
    run_dir = f"{published_dir(env_id, best_model)}/{best_run_id(env_id, best_model)}"
    hf_api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))  # the model repo is public; a token is optional
    try:
        return Path(
            hf_api.hf_hub_download(
                repo_id=os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO),
                repo_type=MODEL_REPO_TYPE,
                filename=f"{run_dir}/{RUN_VIDEO}",
            ),
        )
    except EntryNotFoundError:
        msg = f"its best run {run_dir} has no {RUN_VIDEO}"
        raise NoVideoError(msg) from None
