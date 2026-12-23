"""Application logging configuration."""

import logging
import sys


def configure_logging(level):
    """Configure formatted logging to the console."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level}")
    logging.basicConfig(
        level=numeric_level, format="%(levelname)s %(message)s",
        stream=sys.stdout, force=True
    )
