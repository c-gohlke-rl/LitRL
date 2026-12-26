import argparse


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--no-pipeline", dest="pipeline", action="store_false")
    return parser.parse_args()
