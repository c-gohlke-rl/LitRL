from pathlib import Path

import yaml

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
    assert run_metadata == {"artifact_uri": local_run_path.joinpath("artifacts").as_uri(), "run_id": run_id}
    with store_path.joinpath("0", "meta.yaml").open() as f:
        assert yaml.safe_load(f)["experiment_id"] == "0"
