from pathlib import Path

from lightning import Trainer

from litrl.common.logger import LitRLLogger
from tests.fixtures.lightning.boring import BoringValRewardLoggingActor


class TestMLFlow:
    def test_mlflow_logger(
        self,
        mlflow_trainer: Trainer,
        boring_model: BoringValRewardLoggingActor,
        local_path: Path,
    ) -> None:
        """Test that MLFlow logs to the correct directory."""
        assert mlflow_trainer.logger is not None
        assert isinstance(mlflow_trainer.logger, LitRLLogger)
        assert mlflow_trainer.logger.save_dir is not None
        mlflow_trainer.fit(boring_model)

        for path in mlflow_trainer.logger._logged_model_time:
            assert Path(path).exists()
            assert Path(path).is_relative_to(local_path)
