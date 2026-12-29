from __future__ import annotations

import subprocess  # nosec B404
from typing import TYPE_CHECKING

from huggingface_hub import ModelCardData
from huggingface_hub.repocard import metadata_load

from litrl import __version__
from litrl.common.hub_upload import RunUploader, TrainingRun
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

SCORE = 487.5
# A made-up credential, to see that it stays out of the card.
REMOTE_WITH_TOKEN = "https://someone:SECRET_TOKEN@example.com/someone/their-project.git"  # nosec B105


def cartpole_sac_uploader(tmp_path: Path) -> RunUploader:
    run = TrainingRun(
        cfg=BoringValRewardLoggingActor.default_config,
        env_cfg=BoringValRewardLoggingActor.default_env_config,
        run_id="some-run",
        model_identifier="Sac",
        hub_version=1,
        log_dir=tmp_path,
        mp4_dir=None,
    )
    return RunUploader(run, upload_model=False)


def git(*arguments: str) -> None:
    subprocess.run(["git", *arguments], check=True, capture_output=True)  # nosec B603 B607


def test_card_names_the_env_the_model_and_the_score(tmp_path: Path) -> None:
    readme_path = tmp_path.joinpath("README.md")
    cartpole_sac_uploader(tmp_path).write_readme_metadata(readme_path, best_model_score=SCORE)

    metadata = metadata_load(readme_path)
    assert metadata is not None
    assert metadata["tags"] == ["reinforcement-learning", "CartPole-v1", "pytorch", "custom-implementation", "generic"]
    assert metadata["run_info"] == {"litrl": {"version": __version__}}
    card = ModelCardData(**metadata)
    assert card.model_name == "Sac"
    assert card.eval_results is not None
    (result,) = card.eval_results
    assert (result.task_type, result.dataset_type, result.dataset_name) == (
        "reinforcement-learning",
        "CartPole-v1",
        "CartPole-v1",
    )
    assert (result.metric_type, result.metric_value) == ("mean_reward", SCORE)


def test_card_is_written_from_a_git_repository_without_origin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    git("init")
    readme_path = tmp_path.joinpath("README.md")
    cartpole_sac_uploader(tmp_path).write_readme_metadata(readme_path, best_model_score=SCORE)
    assert metadata_load(readme_path) is not None


def test_card_says_nothing_of_the_repository_of_the_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    git("init")
    git("remote", "add", "origin", REMOTE_WITH_TOKEN)
    git("-c", "user.name=someone", "-c", "user.email=someone@example.com", "commit", "--allow-empty", "-m", "theirs")
    readme_path = tmp_path.joinpath("README.md")
    cartpole_sac_uploader(tmp_path).write_readme_metadata(readme_path, best_model_score=SCORE)
    card = readme_path.read_text()
    assert "SECRET_TOKEN" not in card
    assert "example.com" not in card
    assert "commit_hash" not in card
