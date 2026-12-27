from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import torch
from loguru import logger

from litrl.env.typing import SingleAgentEnv
from litrl.model.sac.agents import SacMultiAgent, SacStochasticAgent
from litrl.model.sac.model import Sac
from litrl.schema.model import MultiagentConfigSchema

if TYPE_CHECKING:
    from litrl.common.agent import Agent
    from litrl.env.static_opponent import StaticOpponentEnv
    from litrl.schema.env import EnvSchema

EnvType = SingleAgentEnv[Any, Any]
OPPONENT_ACTOR = "opponent_actor"  # checkpoint key of the self-play opponent's weights
OPPONENT_GENERATOR = "opponent_generator"  # checkpoint key of the state of the self-play opponent's random stream


class MaSac(Sac[MultiagentConfigSchema[EnvType]]):
    env: StaticOpponentEnv[Any, Any]  # type: ignore[assignment]  # Sac types it as any single-agent env

    def __init__(
        self,
        cfg: MultiagentConfigSchema[EnvType],
        env_cfg: EnvSchema,
    ) -> None:
        super().__init__(cfg, env_cfg)

    def get_opponent(self, env: StaticOpponentEnv[Any, Any]) -> Agent[Any, Any]:
        return env.opponent

    def _opponent_generator(self) -> torch.Generator:
        """Give the self-play opponent its own stream, apart from the ones `Sac` seeds with `seed` to `seed + 3`."""
        return torch.Generator().manual_seed(self.cfg.seed + 4)

    def update_actor(self, env: StaticOpponentEnv[Any, Any]) -> None:
        opponent = self.get_opponent(env)
        if isinstance(opponent, SacMultiAgent):
            logger.info("Updating the opponent")
            opponent.update(deepcopy(self.actor))
            return
        # Any other opponent cannot take the actor, so it is replaced.
        logger.info(f"replacing opponent {opponent} with a SAC agent")
        env.opponent = SacStochasticAgent(deepcopy(self.actor), self._opponent_generator())

    def update_train_opponent_if_good_training_performance(self) -> None:
        score = self.train_reward_metric.compute()
        if (
            score > self.cfg.update_opponent_score
            and self.train_reward_metric._num_vals_seen >= self.train_reward_metric.window  # noqa: SLF001
        ):
            logger.debug(
                f"Running training {score} > {self.cfg.update_opponent_score}, updating training opponent",
            )
            self.update_actor(self.env)
            self.train_reward_metric.reset()

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Save the self-play opponent, which lives in the env and not in the module's weights."""
        super().on_save_checkpoint(checkpoint)
        opponent = self.get_opponent(self.env)
        if isinstance(opponent, SacStochasticAgent):
            checkpoint[OPPONENT_ACTOR] = opponent._actor.state_dict()  # noqa: SLF001
            checkpoint[OPPONENT_GENERATOR] = opponent._generator.get_state()  # noqa: SLF001

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Play against the opponent of the checkpoint; without one, the env keeps the opponent of its config."""
        super().on_load_checkpoint(checkpoint)
        if OPPONENT_ACTOR in checkpoint:
            actor = deepcopy(self.actor)
            actor.load_state_dict(checkpoint[OPPONENT_ACTOR])
            generator = torch.Generator()
            generator.set_state(checkpoint[OPPONENT_GENERATOR])
            self.env.opponent = SacStochasticAgent(actor, generator)

    def on_train_epoch_end(self) -> None:
        self.update_train_opponent_if_good_training_performance()
        super().on_train_epoch_end()

    def on_validation_epoch_end(self) -> None:
        super().on_validation_epoch_end()
