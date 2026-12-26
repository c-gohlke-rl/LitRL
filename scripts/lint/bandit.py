from scripts.common.get_args import get_args
from scripts.common.run import run

if __name__ == "__main__":
    get_args()
    run("python -m bandit litrl demo/backend -r")
    run("python -m bandit tests -r -s B101")  # skip assert
    run("python -m bandit scripts -r -s B605,B607")  # skip shell commands
