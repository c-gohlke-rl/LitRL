from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from litrl.common.config import ConfigId, get_config
from litrl.train import train

LAST_EPOCH = 1


def test_training_resumes_from_a_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for repo in ("HF_MODEL_REPO", "HF_DATASET_REPO"):
        monkeypatch.delenv(repo, raising=False)
    overrides = [
        f"trainer.logger.save_dir={tmp_path}",
        "trainer.limit_train_batches=5",
        "trainer.num_sanity_val_steps=0",
        "model.cfg.warm_start_steps=50",
        "model.cfg.buffer.batch_size=16",
        "model.cfg.val_episodes=1",
    ]
    train(get_config(ConfigId.SAC_CARTPOLE, [*overrides, "trainer.max_epochs=1"]))
    (checkpoint,) = tmp_path.glob("*/*/checkpoints/*.ckpt")
    experiment_id, first_run_id = checkpoint.parts[-4:-2]

    train(
        get_config(
            ConfigId.SAC_CARTPOLE, [*overrides, f"trainer.max_epochs={LAST_EPOCH + 1}", f"load_path={checkpoint}"]
        )
    )

    # The resumed run only saves a checkpoint if it beats the first run's score; its epochs are logged either way.
    client = MlflowClient(str(tmp_path))
    (resumed,) = (run for run in client.search_runs([experiment_id]) if run.info.run_id != first_run_id)
    epochs = client.get_metric_history(resumed.info.run_id, "epoch")
    assert {metric.value for metric in epochs} == {LAST_EPOCH}
