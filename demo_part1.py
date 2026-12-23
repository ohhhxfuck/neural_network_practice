"""Convenient reproducible CLI demonstration of part 1."""

import subprocess
import sys


def main():
    """Feed all seven menu options and the four test inputs."""
    choices = [
        "1", "2,8,1", "relu",
        "2", "data/input/classification.csv", "0.8",
        "3", "0.1", "150", "32",
        "4", "manual", "0.8,0.8",
        "4", "csv", "data/input/prediction.csv",
        "5", "save", "data/output/model.json",
        "5", "load", "data/output/model.json", "6", "7",
    ]
    completed = subprocess.run(
        [sys.executable, "-m", "part1_mlp.app.main"],
        input="\n".join(choices) + "\n", text=True, check=False
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
