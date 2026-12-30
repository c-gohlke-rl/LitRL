import io
from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import HfApi

from litrl.common.config import ConfigId, get_config
from litrl.model.alphago import model as alphago_model
from litrl.model.alphago.gen_dataset import gen_dataset
from litrl.model.alphago.model import AlphaGo
from litrl.model.make import make_model

N_STEPS = 4
SIMULATIONS = 5
DATASET = "mcts_experience/some-id/experience.pt"


@pytest.fixture()
def _no_dataset_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on any upload while no dataset repository is configured."""
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)

    def refuse_upload(*args: object, **kwargs: object) -> None:
        del args, kwargs
        pytest.fail("uploaded a dataset without a repository to upload to")

    monkeypatch.setattr(HfApi, "create_commit", refuse_upload)


@pytest.mark.usefixtures("_no_dataset_repo")
def test_dataset_is_generated_without_a_dataset_repo() -> None:
    experience = gen_dataset(buffer_size=N_STEPS, simulations=SIMULATIONS, exploration_coef=1, seed=0)
    assert len(experience.to_tensordict()) == N_STEPS
    # No game ends within these steps: the outcome comes from playing the last game to its end.
    assert bool(torch.isin(experience.outcome, torch.tensor([-1.0, 0.0, 1.0])).all())


def test_generated_dataset_is_uploaded_without_a_file_in_the_working_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    uploaded: list[Any] = []
    monkeypatch.setenv("HF_DATASET_REPO", "someone/datasets")

    def create_commit(_: HfApi, *, operations: list[Any], **kwargs: Any) -> None:
        del kwargs
        uploaded.extend(operations)

    monkeypatch.setattr(HfApi, "create_commit", create_commit)

    experience = gen_dataset(buffer_size=N_STEPS, simulations=SIMULATIONS, exploration_coef=1, seed=0)

    (operation,) = uploaded
    published = torch.load(io.BytesIO(operation.path_or_fileobj), weights_only=False)
    assert torch.equal(published.visits, experience.visits)
    assert list(Path.cwd().iterdir()) == []


@pytest.mark.usefixtures("_no_dataset_repo")
def test_training_data_is_generated_without_a_dataset_repo() -> None:
    overrides = [f"model.cfg.warm_start_steps={N_STEPS}", f"model.cfg.buffer.batch_size={N_STEPS}"]
    model = make_model(get_config(ConfigId.ALPHAGO_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, AlphaGo)
    assert len(model.train_dataloader().buffer) == N_STEPS


def test_generated_dataset_searches_with_the_configured_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    searched: list[tuple[int, float]] = []

    def generate(buffer_size: int, *, simulations: int, exploration_coef: float, seed: int) -> Any:
        searched.append((simulations, exploration_coef))
        return gen_dataset(buffer_size=buffer_size, simulations=1, exploration_coef=exploration_coef, seed=seed)

    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    monkeypatch.setattr(alphago_model, "gen_dataset", generate)
    overrides = [
        f"model.cfg.warm_start_steps={N_STEPS}",
        f"model.cfg.buffer.batch_size={N_STEPS}",
        f"model.cfg.dataset_simulations={SIMULATIONS}",
        "model.cfg.dataset_exploration=2.5",
    ]
    model = make_model(get_config(ConfigId.ALPHAGO_CONNECT_FOUR, overrides=overrides))
    model.train_dataloader()
    assert searched == [(SIMULATIONS, 2.5)]


def test_training_data_is_read_from_the_configured_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    dataset_file = tmp_path.joinpath("experience.pt")
    torch.save(gen_dataset(buffer_size=N_STEPS + 1, simulations=SIMULATIONS, exploration_coef=1, seed=0), dataset_file)
    monkeypatch.setenv("HF_DATASET_REPO", "someone/datasets")
    requested: list[tuple[str, str]] = []

    def download(repo_id: str, filename: str, **_: Any) -> str:
        requested.append((repo_id, filename))
        return str(dataset_file)

    monkeypatch.setattr(alphago_model, "hf_hub_download", download)
    monkeypatch.setattr(alphago_model, "gen_dataset", lambda **_: pytest.fail("generated a dataset"))
    overrides = [f"model.cfg.dataset={DATASET}", f"model.cfg.buffer.batch_size={N_STEPS}"]
    model = make_model(get_config(ConfigId.ALPHAGO_CONNECT_FOUR, overrides=overrides))
    assert isinstance(model, AlphaGo)

    assert len(model.train_dataloader().buffer) == N_STEPS + 1
    assert requested == [("someone/datasets", DATASET)]
