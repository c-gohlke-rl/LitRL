from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic

import torch
from lightning import LightningModule
from lightning.pytorch.loggers import MLFlowLogger

from litrl.schema.model import ModelConfigSchemaType

if TYPE_CHECKING:
    import numpy as np
    from torchrl.data.replay_buffers.replay_buffers import TensorDictReplayBuffer

    from litrl.env.env import Env
    from litrl.schema.env import EnvSchema

GENERATORS = "generators"  # checkpoint key of the states of the run's random streams
EPISODE = "episode"  # checkpoint key of the training env and its episode in progress
BUFFER_DIR = "buffer"  # directory of the replay buffer's entries, in the directory of the checkpoint


class LitRLModule(LightningModule, ABC, Generic[ModelConfigSchemaType]):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.buffer: "TensorDictReplayBuffer"
        self.obs: "torch.Tensor"
        self.cfg: "ModelConfigSchemaType"
        self.env_cfg: "EnvSchema"
        self.opponent_generators: "list[np.random.Generator]"  # streams of the opponents built from the config

    def _generators(self) -> "list[np.random.Generator]":
        """Return the numpy random streams of the run, in the order a checkpoint keeps their states."""
        envs: "tuple[Env[Any, Any], Env[Any, Any]]" = (self.env, self.val_env)  # type: ignore[assignment]  # each model builds its own
        return [generator for env in envs for generator in env.generators()] + self.opponent_generators

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Save where the run's random streams are and the replay buffer's entries, so that a resumed run continues.

        The entries go to files next to the checkpoint: the checkpoint itself only holds how many there are.
        """
        super().on_save_checkpoint(checkpoint)
        # A checkpoint is only saved for a new best epoch, and a run is published with the video of its best epoch.
        self._ensure_validation_video()
        checkpoint_dir = self.trainer.checkpoint_callback.dirpath  # type: ignore[union-attr]  # a ModelCheckpoint
        self.buffer.storage.save_filled(Path(checkpoint_dir, BUFFER_DIR))
        checkpoint[GENERATORS] = {
            "torch": torch.get_rng_state(),
            "numpy": [generator.bit_generator.state for generator in self._generators()],
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Take the replay buffer and the random streams back from a training checkpoint and the files next to it.

        A published checkpoint has no training loop's state: it only gives the weights.
        """
        super().on_load_checkpoint(checkpoint)
        if "loops" in checkpoint:
            # Lightning saves the buffer as the train dataloader, and only restores it into a run stopped mid-epoch.
            (buffer_state,) = checkpoint["loops"]["fit_loop"]["state_dict"]["combined_loader"]
            self.buffer.load_state_dict(buffer_state)
            checkpoint_dir = Path(self.trainer.ckpt_path).parent  # type: ignore[arg-type]  # set when resuming
            self.buffer.storage.load_filled(checkpoint_dir.joinpath(BUFFER_DIR))
            torch.set_rng_state(checkpoint[GENERATORS]["torch"])
            for generator, state in zip(self._generators(), checkpoint[GENERATORS]["numpy"], strict=True):
                generator.bit_generator.state = state

    def on_validation_epoch_end(self) -> None:
        """Log the epoch's validation videos to the MLflow run."""
        super().on_validation_epoch_end()
        if self.trainer.sanity_checking or not isinstance(self.logger, MLFlowLogger):
            return
        for video in self._epoch_videos():
            self.logger.experiment.log_artifact(self.logger.run_id, str(video), artifact_path="videos")

    def _epoch_videos(self) -> list[Path]:
        """Return the videos that the validation env recorded in the current epoch."""
        val_env: Env[Any, Any] = self.val_env  # type: ignore[assignment]  # each model builds its own
        if val_env.recording:
            # The last episode's video is otherwise only written at the next reset.
            val_env.stop_recording()
        return sorted(val_env.video_folder.glob(f"*-epoch-{self.current_epoch}.mp4"))

    def _is_video_epoch(self) -> bool:
        """Tell whether the validation of the current epoch records videos."""
        return self.current_epoch % self.env_cfg.render_each_n_episodes == 0

    @abstractmethod
    def _record_validation_video(self) -> None:
        """Play one validation episode that is recorded to a video named after the current epoch."""

    def _ensure_validation_video(self) -> None:
        """Record a video of the current epoch if its validation recorded none, and log it to the MLflow run."""
        if len(self._epoch_videos()) > 0:
            return
        self._record_validation_video()
        if isinstance(self.logger, MLFlowLogger):
            for video in self._epoch_videos():
                self.logger.experiment.log_artifact(self.logger.run_id, str(video), artifact_path="videos")
