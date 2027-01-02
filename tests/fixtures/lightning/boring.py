from typing import Any

import torch
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.utilities.types import STEP_OUTPUT
from tensordict import TensorDict
from torchrl.data import LazyMemmapStorage, TensorDictReplayBuffer

from litrl.env.typing import GymId
from litrl.schema.callback import Metric
from litrl.schema.env import EnvSchema
from litrl.schema.model import BufferSchema, NetworkType, SacConfigSchema


class BoringValRewardLoggingActor(BoringModel):
    hub_version = 1
    default_config = SacConfigSchema[Any](
        seed=123,
        lr=0.001,
        n_hidden_layers=2,
        hidden_size=32,
        warm_start_steps=1,
        buffer=BufferSchema(
            batch_size=2,
            max_size=2,
        ),
        network=NetworkType.MLP,
        val_episodes=1,
        target_entropy_scale=0.5,
        target_entropy_scale_end=0.5,
        target_entropy_anneal_steps=1,
        gamma=0.99,
        env_steps_per_training_step=1,
        target_update_interval=1,
        tau=0.005,
    )
    default_env_config = EnvSchema(
        id=GymId.CARTPOLE, opponent=None, val_opponent=None, max_steps_without_reward=None, life_loss_reward=None
    )

    def __init__(self, cfg: SacConfigSchema[Any] = default_config) -> None:
        super().__init__()
        self.cfg = cfg
        self.env_cfg = self.default_env_config
        self.obs = torch.empty((32,))
        self.buffer = TensorDictReplayBuffer(
            storage=LazyMemmapStorage(max_size=10),
            batch_size=2,
        )
        td = TensorDict({"obs": torch.empty((1, 32))}, batch_size=1)
        self.buffer.add(td)

    def validation_step(self, batch: Any, batch_idx: int) -> STEP_OUTPUT:
        self.log(Metric.VAL_REWARD.value, float(self.current_epoch))
        return super().validation_step(batch, batch_idx)
