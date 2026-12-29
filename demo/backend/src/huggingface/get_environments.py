from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from huggingface_hub import HfApi
import os

from litrl.common.hub_upload import DEFAULT_MODEL_REPO, MODEL_REPO_TYPE, RESULTS_FILE
from litrl.common.load import published_dir
from litrl.env.typing import GymId, PettingZooId
from litrl.model.typing import ModelId


def get_environments(hf_api: HfApi) -> list[str]:
    """List the environments with published runs that this version can load."""
    repo_id = os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO)
    files = set(hf_api.list_repo_files(repo_id, repo_type=MODEL_REPO_TYPE))
    environments: list[GymId | PettingZooId] = [*GymId, *PettingZooId]
    return [
        env.value
        for env in environments
        if any(f"{published_dir(env, model)}/{RESULTS_FILE}" in files for model in ModelId)
    ]
