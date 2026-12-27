from __future__ import annotations

from typing import TYPE_CHECKING, Type

from pydantic import ConfigDict, PositiveInt, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.env.typing import GymId, PettingZooId  # noqa: TCH001
from litrl.schema.agent import OpponentSchema  # noqa: TCH001

if TYPE_CHECKING:
    from typing_extensions import Self


@pydantic_dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class EnvSchema:
    id: GymId | PettingZooId  # noqa: A003
    opponent: OpponentSchema | None  # the other player of a two-player env while training
    val_opponent: OpponentSchema | None  # the other player of a two-player env while validating
    render_each_n_episodes: PositiveInt  # a video is recorded for one validation episode out of this many

    @field_validator("render_each_n_episodes")
    @classmethod
    def validate_render_each_n_episodes(cls: Type[Self], render_each_n_episodes: int) -> int:  # noqa: UP006
        """Reject a value that leaves epochs without a video: publishing a run needs the video of its best epoch."""
        if render_each_n_episodes != 1:
            msg = (
                f"'render_each_n_episodes' must be 1, got: {render_each_n_episodes}. "
                "A run is published with the video of its best epoch, and only 1 records a video in every epoch."
            )
            raise ValueError(msg)
        return render_each_n_episodes
