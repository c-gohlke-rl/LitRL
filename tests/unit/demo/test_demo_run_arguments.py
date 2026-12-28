import subprocess  # nosec B404
import sys
from pathlib import Path

BACKEND = Path(__file__).parents[3] / "demo" / "backend"


def test_run_accepts_its_log_argument() -> None:
    """`--help` ends the script once its arguments are parsed, before the server starts."""
    result = subprocess.run(  # nosec B603
        [sys.executable, "run.py", "--log", "debug", "--help"],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--log LOG" in result.stdout
