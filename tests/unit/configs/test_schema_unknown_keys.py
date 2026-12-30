import pytest
from pydantic import ValidationError

from litrl.common.config import ConfigId, get_config
from litrl.schema.agent import MCTSOpponentSchema, OpponentAgent
from litrl.schema.callback import CheckpointMode, Metric

SIMULATIONS = 500


@pytest.mark.parametrize(
    "override",
    [
        "trainer.acelerator=gpu",
        "trainer.logger.experiment=test",
        "trainer.callbacks=[{mode: max, monitor: val_reward, patience: 3}]",
        "env.render_fps=30",
        "env.opponent.depth=3",
        "model.cfg.buffer.batchsize=16",
    ],
)
def test_unknown_key_is_rejected(override: str) -> None:
    """A mistyped or unsupported key must fail loudly instead of being dropped."""
    with pytest.raises(ValidationError, match="Unexpected keyword argument"):
        get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=[override])


@pytest.mark.parametrize("override", ["load_path", "model.cfg.warm_start_steps"])
def test_override_without_a_value_is_rejected(override: str) -> None:
    with pytest.raises(ValueError, match=f"'{override}' sets no value"):
        get_config(ConfigId.EXPERT_ITERATION_CONNECT_FOUR, overrides=[override])


def test_declared_keys_reach_the_schema() -> None:
    config = get_config(ConfigId.MASAC_CONNECT_FOUR)
    callback = config.trainer.callbacks[0]
    assert (callback.mode, callback.monitor) == (CheckpointMode.MAX, Metric.VAL_REWARD)
    assert config.env.val_opponent == MCTSOpponentSchema(
        agent=OpponentAgent.MCTS, simulations=SIMULATIONS, exploration=1
    )
