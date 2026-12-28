import sys

import pytest

from litrl.env.make import make
from litrl.env.typing import GymId


@pytest.mark.parametrize("package", ["ale_py", "cv2"])
def test_atari_env_without_the_atari_extra_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch, package: str
) -> None:
    monkeypatch.setitem(sys.modules, package, None)  # `None` makes the import raise ModuleNotFoundError

    with pytest.raises(ModuleNotFoundError) as error:
        make(GymId.BREAKOUT)

    assert str(error.value) == (
        "BreakoutNoFrameskip-v4 needs the Atari emulator (ale-py) and opencv, which are not installed. "
        'Install them with: pip install "litrl[atari]"'
    )
    assert error.value.name == package
