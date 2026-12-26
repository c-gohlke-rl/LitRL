from scripts.common.get_args import get_args
from scripts.common.run import run

if __name__ == "__main__":
    get_args()
    run("python -m pytest tests --nbmake notebooks/example --cov=litrl")
