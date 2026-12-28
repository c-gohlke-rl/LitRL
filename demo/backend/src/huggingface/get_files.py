from __future__ import annotations

import os
from pathlib import Path

import yaml
from huggingface_hub import HfApi
from loguru import logger
from pydantic import TypeAdapter

from litrl.common.huggingface import DEFAULT_MODEL_REPO
from litrl.common.load import best_run_id
from litrl.env.typing import GymId, PettingZooId
from litrl.model.typing import ModelId
from src.constants import MODEL_REPO_TYPE, RUN_VIDEO


def get_mp4_paths(environments: list[str]) -> dict[str, Path]:
    return {env: get_best(env) for env in environments}


def get_best(env: str) -> Path:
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
    best_model_type = max(env_results, key=lambda model: env_results[model])
    env_id = TypeAdapter(GymId | PettingZooId).validate_python(env)  # the env is a folder name
    best_model = best_run_id(env_id, ModelId(best_model_type))
    return Path(
        hf_api.hf_hub_download(
            repo_id=repo_id,
            repo_type=MODEL_REPO_TYPE,
            filename=f"models/{env}/{best_model_type}/{best_model}/{RUN_VIDEO}",
        ),
    )
