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
    assert config.env.val_opponent == MCTSOpponentSchema(agent=OpponentAgent.MCTS, simulations=SIMULATIONS)


def test_dotted_override_of_the_agent_drops_the_keys_of_the_agent_it_replaces() -> None:
    config = get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=["env.val_opponent.agent=random"])
    assert config.env.val_opponent == RandomOpponentSchema(agent=OpponentAgent.RANDOM)


def test_dotted_override_of_the_agent_is_completed_by_later_overrides() -> None:
    overrides = ["env.opponent.agent=mcts", f"env.opponent.simulations={SIMULATIONS}"]
    config = get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=overrides)
    assert config.env.opponent == MCTSOpponentSchema(agent=OpponentAgent.MCTS, simulations=SIMULATIONS)
    with pytest.raises(ValidationError, match="simulations"):
        get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=["env.opponent.agent=mcts"])


def test_dotted_override_of_the_same_agent_keeps_the_other_keys_of_the_node() -> None:
    written = get_config(ConfigId.MASAC_CONNECT_FOUR)
    config = get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=["env.val_opponent.agent=mcts"])
    assert config.env.val_opponent == written.env.val_opponent


@pytest.mark.parametrize("override", ["env.val_opponent.agnt=random", "env.val_opponent.simulatons=5"])
def test_mistyped_key_of_an_opponent_is_refused(override: str) -> None:
    with pytest.raises(ValidationError, match=override.rpartition(".")[2].partition("=")[0]):
        get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=[override])


def test_later_override_is_applied_on_top_of_an_earlier_one() -> None:
    overrides = ["env.val_opponent={agent: random}", f"env.opponent={{agent: mcts, simulations: {SIMULATIONS}}}"]
    config = get_config(ConfigId.MASAC_CONNECT_FOUR, overrides=[*overrides, "env.opponent.simulations=5"])
    assert config.env.opponent == MCTSOpponentSchema(agent=OpponentAgent.MCTS, simulations=5)
