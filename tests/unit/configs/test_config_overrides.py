import pytest
from pydantic import ValidationError

from litrl.common.config import ConfigId, get_config
from litrl.schema.agent import MCTSOpponentSchema, OpponentAgent, RandomOpponentSchema

SIMULATIONS = 20


def test_mapping_override_replaces_the_node_of_the_file() -> None:
    config = get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=["env.val_opponent={agent: random}"])
    assert config.env.val_opponent == RandomOpponentSchema(agent=OpponentAgent.RANDOM)


def test_dotted_override_keeps_the_other_keys_of_the_node() -> None:
    config = get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=[f"env.val_opponent.simulations={SIMULATIONS}"])
    assert config.env.val_opponent == MCTSOpponentSchema(
        agent=OpponentAgent.MCTS, simulations=SIMULATIONS, exploration=1
    )
    with pytest.raises(ValidationError, match="simulations"):
        get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=["env.val_opponent.agent=random"])


def test_later_override_is_applied_on_top_of_an_earlier_one() -> None:
    overrides = [
        "env.val_opponent={agent: random}",
        f"env.opponent={{agent: mcts, simulations: {SIMULATIONS}, exploration: 1}}",
    ]
    config = get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=[*overrides, "env.opponent.simulations=5"])
    assert config.env.opponent == MCTSOpponentSchema(agent=OpponentAgent.MCTS, simulations=5, exploration=1)
