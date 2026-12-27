from pathlib import Path

import pytest

from litrl.common.config import ConfigId, get_config
from litrl.train import train


def test_run_stores_its_checkpoint_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for repo in ("HF_MODEL_REPO", "HF_DATASET_REPO"):
        monkeypatch.delenv(repo, raising=False)
    overrides = [
        f"trainer.logger.save_dir={tmp_path}",
        "trainer.max_epochs=1",
        "trainer.limit_train_batches=5",
        "trainer.num_sanity_val_steps=0",
        "model.cfg.warm_start_steps=50",
        "model.cfg.buffer.batch_size=16",
        "model.cfg.val_episodes=1",
    ]

    train(get_config(ConfigId.SAC_CARTPOLE, overrides))

    (checkpoint,) = tmp_path.rglob("*.ckpt")
    assert checkpoint.parent.name == "checkpoints"
