from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from typing_extensions import Self

from pydantic import ConfigDict, NonNegativeInt, PositiveFloat, PositiveInt, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import EnvType
from litrl.schema.agent import ValOpponentSchema


class NetworkType(Enum):
    MLP = "mlp"  # dense layers on the flattened observation
    CNN = "cnn"  # convolutions on stacked frames of pixels


@pydantic_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class BufferSchema:
    batch_size: int
    max_size: int


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class ModelConfigSchema(Generic[EnvType]):
    """Config that every model reads."""

    seed: int
    lr: float
    hidden_size: int
    n_hidden_layers: int
    buffer: BufferSchema
    network: NetworkType
    val_episodes: PositiveInt  # episodes per validation; their mean reward picks the best checkpoint
    warm_start_steps: PositiveInt  # steps of experience collected before the first training step

    @field_validator("lr")
    @classmethod
    def validate_lr(cls: type[Self], lr: float) -> float:
        if lr < 0:
            msg = f"'lr' can't be less than 0, got: {lr}"
            raise ValueError(msg)
        return lr


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class SacConfigSchema(ModelConfigSchema[EnvType]):
    target_entropy_scale: float
    gamma: float  # discount of future rewards
    tau: float  # share of the critic copied into its target after each training step


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class MultiagentConfigSchema(SacConfigSchema[EnvType]):
    """Config of a model that trains against an opponent it periodically replaces with itself."""

    update_opponent_score: float


class SelectionRule(Enum):
    UCB = "ucb"  # tries every move once, then follows the outcomes and the visit counts
    PUCT = "puct"  # follows the outcomes and the actor's probability of each move


class CriticTarget(Enum):
    ROOT_VALUE = "root_value"  # the mean value of the search on the position
    OUTCOME = "outcome"  # the reward at the end of the game the position was played in


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class AlphaGoConfigSchema(ModelConfigSchema[EnvType]):
    # Path of an MCTS dataset in the HF_DATASET_REPO repository to train on; None generates a dataset.
    dataset: str | None
    warm_start_steps: PositiveInt  # steps of the generated dataset; not read when `dataset` is set
    dataset_simulations: PositiveInt  # MCTS simulations per step of the generated dataset; not read either
    dataset_exploration: PositiveFloat  # weight of the visit counts in that search; not read either
    # Games per epoch that an MCTS on the critic plays against itself and adds to the dataset; 0 for none.
    self_play_games: NonNegativeInt
    self_play_simulations: PositiveInt  # MCTS simulations per move of those games
    self_play_selection: SelectionRule  # how the search of those games picks the moves it explores
    # Weight of the search's exploration term: the actor's probabilities under `puct`, the visit counts under `ucb`.
    self_play_exploration: PositiveFloat
    self_play_prior_temperature: PositiveFloat  # divides the actor's logits under `puct`; not read under `ucb`
    critic_target: CriticTarget  # what the critic learns to predict on a recorded position
    # Self-play games per validation that are never trained on; the losses on them are logged. 0 for none.
    val_self_play_games: NonNegativeInt
    # Validation plays each opponent every `every_n_epochs` epochs; metrics and videos carry the opponent's name.
    # `val_reward` is only logged, and a checkpoint only saved, in the epochs that play all of them.
    val_opponents: list[ValOpponentSchema]

    @field_validator("network")
    @classmethod
    def validate_network(cls: type[Self], network: NetworkType) -> NetworkType:
        if network is not NetworkType.MLP:
            msg = f"AlphaGo only builds an MLP, got network: {network.value}"
            raise ValueError(msg)
        return network

    @field_validator("val_opponents")
    @classmethod
    def validate_val_opponents(
        cls: type[Self],
        val_opponents: list[ValOpponentSchema],
    ) -> list[ValOpponentSchema]:
        names = [opponent.name for opponent in val_opponents]
        if len(set(names)) != len(names):
            msg = f"'val_opponents' name the metrics and videos and must differ, got: {names}"
            raise ValueError(msg)
        return val_opponents


ModelConfigSchemaType = TypeVar("ModelConfigSchemaType", bound=ModelConfigSchema[Any])
