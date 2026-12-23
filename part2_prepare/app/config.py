"""Configuration loaded from CLI arguments, environment and defaults."""

import argparse
import os


def build_parser():
    """Return parser for prepare and doctor commands."""
    parser = argparse.ArgumentParser(description="Dataset preparation utility")
    parser.add_argument(
        "--log-level", default=os.getenv("NN_LOG_LEVEL", "INFO")
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Convert files to NumPy")
    prepare.add_argument(
        "--path", default=os.getenv("NN_DATA", "data/input/images")
    )
    prepare.add_argument("--ext", nargs="+", default=["png", "jpg", "jpeg"])
    prepare.add_argument(
        "--output", default=os.getenv("NN_OUTPUT", "data/output/prepared.npy")
    )
    prepare.add_argument("--size", type=int, default=64)
    commands.add_parser("doctor", help="Check libraries and environment")
    return parser
