from scripts.common.get_args import get_args
from scripts.common.run import run

if __name__ == "__main__":
    args = get_args()
    command = "python -m ruff litrl tests demo/backend scripts"
    if not args.pipeline:
        command += " --fix"

    run(command)
