from pathlib import Path

import yaml
from mlflow.tracking import MlflowClient

from litrl.common.mlflow import copy_run_to_store


def test_copied_run_points_to_its_local_artifacts(tmp_path: Path) -> None:
    run_id = "abc"
    run_path = tmp_path.joinpath("download")
    run_path.joinpath("artifacts").mkdir(parents=True)
    run_path.joinpath("artifacts", "video.mp4").touch()
    with run_path.joinpath("meta.yaml").open("w") as f:
        yaml.dump({"artifact_uri": "file:///trainer/mlruns/0/abc/artifacts", "run_id": run_id}, f)
    store_path = tmp_path.joinpath("mlruns")

    copy_run_to_store(run_path, store_path, run_id)

    local_run_path = store_path.joinpath("0", run_id)
    assert local_run_path.joinpath("artifacts", "video.mp4").exists()
    with local_run_path.joinpath("meta.yaml").open() as f:
        run_metadata = yaml.safe_load(f)
    assert run_metadata == {
        "artifact_uri": local_run_path.joinpath("artifacts").as_uri(),
        "experiment_id": "0",
        "run_id": run_id,
    }
    with store_path.joinpath("0", "meta.yaml").open() as f:
        assert yaml.safe_load(f)["experiment_id"] == "0"


def test_copied_run_is_listed_whatever_experiment_it_was_trained_in(tmp_path: Path) -> None:
    trained_in = MlflowClient(str(tmp_path.joinpath("trainer")))
    experiment_id = trained_in.create_experiment("some experiment")
    run_id = trained_in.create_run(experiment_id).info.run_id
    trained_in.log_metric(run_id, "val_reward", 1.0)
    store_path = tmp_path.joinpath("mlruns")

    copy_run_to_store(tmp_path.joinpath("trainer", experiment_id, run_id), store_path, run_id)

    (run,) = MlflowClient(str(store_path)).search_runs(["0"])
    assert run.info.run_id == run_id
    assert run.data.metrics == {"val_reward": 1.0}
