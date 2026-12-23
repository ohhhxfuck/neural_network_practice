"""Command line entry point for data preprocessing."""

import importlib.util
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .config import build_parser
from .logging_config import configure_logging


def doctor():
    """Print Python, package and directory checks plus nvidia-smi status."""
    print(f"Python: {sys.version.split()[0]}")
    for package in ("numpy", "PIL", "tensorflow", "torch"):
        available = importlib.util.find_spec(package) is not None
        print(f"{package}: {'available' if available else 'not installed'}")
    print("TensorFlow/PyTorch: optional, not required for this project.")
    print(f"Working directory: {Path.cwd()}")
    print(f"NN_DATA: {os.getenv('NN_DATA', 'not set')}")
    binary = shutil.which("nvidia-smi")
    try:
        result = subprocess.run(
            [binary or "nvidia-smi", "--query-gpu=name,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False
        )
        if result.returncode == 0:
            print(f"NVIDIA GPU/driver detected: {result.stdout.strip()}")
            print("CUDA runtime availability in ML framework not tested.")
        else:
            print(f"CUDA/GPU check unavailable: exit {result.returncode}")
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"CUDA/GPU check unavailable: {type(error).__name__}")
    missing = any(importlib.util.find_spec(p) is None
                  for p in ("numpy", "PIL"))
    return int(missing)


def prepare(args):
    """Scan, combine and save data; report size, range and elapsed time."""
    from .scanner import combine, save_array, scan_files

    start = time.perf_counter()
    files = scan_files(args.path, args.ext)
    logging.info("Matched %d files", len(files))
    array = combine(files, args.size)
    output = save_array(array, args.output)
    print(f"Files: {len(files)}")
    print(f"Shape: {array.shape}; dtype: {array.dtype}")
    print(f"Range: [{array.min():.6f}, {array.max():.6f}]")
    print(f"Output: {output}; bytes: {output.stat().st_size}")
    print(f"Time: {time.perf_counter() - start:.4f} s")
    return 0


def main():
    """Dispatch CLI commands and return a nonzero status on invalid input."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        configure_logging(args.log_level)
        if args.command == "doctor":
            return doctor()
        from .scanner import PrepareError
        try:
            return prepare(args)
        except (PrepareError, OSError, MemoryError) as error:
            logging.error("%s", error)
            return 1
    except (ValueError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
