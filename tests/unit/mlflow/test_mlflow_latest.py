from pathlib import Path
from typing import Generator

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from litrl.common.mlflow import get_latest_path, get_load_path

TAGS = {"model": "litrl.model.sac.model.Sac", "env": "CartPole-v1"}
TRAINED_EPOCHS = 20


@pytest.fixture()
def tracking_dir(tmp_path: Path) -> Generator[Path, None, None]:
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tmp_path.as_uri())
    yield tmp_path
    mlflow.set_tracking_uri(previous_uri)


def finished_run(
    tracking_dir: Path, end_time: int | None, tags: dict[str, str] | None = None, epochs: int = 20
) -> Path:
    """Record a run with a checkpoint, finished unless it has no end time, and return the checkpoint path."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name("test")
    experiment_id = experiment.experiment_id if experiment is not None else client.create_experiment("test")
    run = client.create_run(experiment_id, tags=TAGS if tags is None else tags)
    run_id = run.info.run_id
    client.log_metric(run_id, "epoch", epochs)
    if end_time is not None:
        client.set_terminated(run_id, end_time=end_time)
    checkpoint = tracking_dir.joinpath(experiment_id, run_id, "checkpoints", "model.ckpt")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    return checkpoint


def test_latest_finds_an_earlier_run(tracking_dir: Path) -> None:
    checkpoint = finished_run(tracking_dir, end_time=1000)
    assert get_latest_path(TAGS) == checkpoint
    assert get_load_path(TAGS, "latest") == checkpoint


def test_latest_is_the_run_that_ended_last(tracking_dir: Path) -> None:
    ended_last = finished_run(tracking_dir, end_time=3000)
    finished_run(tracking_dir, end_time=1000)
    finished_run(tracking_dir, end_time=2000)
    assert get_latest_path(TAGS) == ended_last


def test_latest_finds_a_run_of_one_epoch(tracking_dir: Path) -> None:
    checkpoint = finished_run(tracking_dir, end_time=1000, epochs=0)
    assert get_latest_path(TAGS) == checkpoint


def test_latest_ignores_other_models(tracking_dir: Path) -> None:
    same_model = finished_run(tracking_dir, end_time=1000)
    finished_run(tracking_dir, end_time=2000, tags={**TAGS, "model": "litrl.model.alphago.model.AlphaGo"})
    assert get_latest_path(TAGS) == same_model


def test_latest_fails_when_no_run_has_a_checkpoint(tracking_dir: Path) -> None:
    finished_run(tracking_dir, end_time=1000, tags={**TAGS, "model": "litrl.model.alphago.model.AlphaGo"})
    finished_run(tracking_dir, end_time=2000).unlink()
    filters = r"tags\.model = 'litrl\.model\.sac\.model\.Sac' AND tags\.env = 'CartPole-v1'"
    with pytest.raises(FileNotFoundError, match=f"1 runs match `{filters}` and none of them has a checkpoint"):
        get_latest_path(TAGS)


def test_latest_skips_a_run_that_saved_no_checkpoint(tracking_dir: Path) -> None:
    with_checkpoint = finished_run(tracking_dir, end_time=1000)
    finished_run(tracking_dir, end_time=2000).unlink()
    assert get_latest_path(TAGS) == with_checkpoint


def test_latest_takes_a_run_that_never_ended_only_after_the_ended_ones(tracking_dir: Path) -> None:
    ended = finished_run(tracking_dir, end_time=1000)
    never_ended = finished_run(tracking_dir, end_time=None)  # started after the other one ended
    assert get_latest_path(TAGS) == ended
    ended.unlink()
    assert get_latest_path(TAGS) == never_ended
