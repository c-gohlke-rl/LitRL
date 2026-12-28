from __future__ import annotations

import os
from pathlib import Path

import yaml
from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError
from loguru import logger
from pydantic import TypeAdapter

from litrl.common.huggingface import DEFAULT_MODEL_REPO
from litrl.common.load import best_run_id
from litrl.env.typing import GymId, PettingZooId
from litrl.model.typing import ModelId
from src.constants import MODEL_REPO_TYPE, RUN_VIDEO


def get_mp4_paths(environments: list[str]) -> dict[str, Path]:
    """Map each environment to the video of its best run, leaving out the environments that have none."""
    mp4_paths = {env: get_best(env) for env in environments}
    return {env: mp4_path for env, mp4_path in mp4_paths.items() if mp4_path is not None}


def get_best(env: str) -> Path | None:
    hf_api = HfApi(token=os.environ.get("HUGGINGFACE_TOKEN"))  # the model repo is public; a token is optional
    repo_id = os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO)
    hf_env_results_path = f"models/{env}/results.yaml"
    local_env_results_path = hf_api.hf_hub_download(
        repo_id=repo_id,
        repo_type=MODEL_REPO_TYPE,
        filename=hf_env_results_path,
    )
    with Path(local_env_results_path).open() as f:
        env_results = yaml.safe_load(f)
    for model in [model for model in env_results if model not in ModelId]:
        logger.warning(f"Skipping models/{env}/{model}: not a model this version knows")
        del env_results[model]
    if not env_results:
        logger.warning(f"Skipping models/{env}: none of its models is one this version knows")
        return None
    best_model_type = max(env_results, key=lambda model: env_results[model])
    env_id = TypeAdapter(GymId | PettingZooId).validate_python(env)  # the env is a folder name
    best_model = best_run_id(env_id, ModelId(best_model_type))
    try:
        return Path(
            hf_api.hf_hub_download(
                repo_id=repo_id,
                repo_type=MODEL_REPO_TYPE,
                filename=f"models/{env}/{best_model_type}/{best_model}/{RUN_VIDEO}",
            ),
        )
    except EntryNotFoundError:
        logger.warning(f"Skipping models/{env}: its best run {best_model_type}/{best_model} has no {RUN_VIDEO}")
        return None
