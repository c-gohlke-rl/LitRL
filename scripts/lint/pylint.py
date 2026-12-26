from scripts.common.get_args import get_args
from scripts.common.run import run

if __name__ == "__main__":
    get_args()
    command = "python -m pylint litrl tests demo/backend scripts"
    run(command)
