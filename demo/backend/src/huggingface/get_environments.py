from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from huggingface_hub import HfApi
import os

from loguru import logger

from litrl.common.hub_upload import DEFAULT_MODEL_REPO, MODEL_REPO_TYPE, MODELS_DIR, RESULTS_FILE
from litrl.env.typing import GymId, PettingZooId
from src.constants import ENV_RESULTS_FILE_DEPTH


def get_environments(hf_api: HfApi) -> list[str]:
    environments: list[str] = []
    files = hf_api.list_repo_files(os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO), repo_type=MODEL_REPO_TYPE)
    for file in files:
        vals = file.split("/")
        # e.g. ['models', 'CartPole-v1', 'results.yaml']
        if len(vals) == ENV_RESULTS_FILE_DEPTH and vals[2] == RESULTS_FILE and vals[0] == MODELS_DIR:
            if vals[1] in GymId or vals[1] in PettingZooId:
                environments.append(vals[1])
            else:
                logger.warning(f"Skipping models/{vals[1]}: not an environment this version knows")
    return environments
