"""Benchmark CLI for sequential and parallel augmentation."""

import argparse
import json
import logging
import os
from pathlib import Path
import time

import numpy as np

from part2_prepare.app.logging_config import configure_logging
from part2_prepare.app.scanner import PrepareError, scan_files, save_array
from .producer_consumer import parallel, sequential


def main():
    """Compare serial/parallel results and save performance JSON."""
    parser = argparse.ArgumentParser(description="Parallel image augmentation")
    parser.add_argument(
        "--path", default=os.getenv("NN_DATA", "data/input/images")
    )
    parser.add_argument("--ext", nargs="+", default=["png", "jpg", "jpeg"])
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--readers", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/output/augmented.npy")
    parser.add_argument(
        "--report", default="data/output/performance_report.json"
    )
    parser.add_argument(
        "--log-level", default=os.getenv("NN_LOG_LEVEL", "INFO")
    )
    args = parser.parse_args()
    try:
        configure_logging(args.log_level)
        if min(args.size, args.readers, args.workers) <= 0 or args.seed < 0:
            raise PrepareError(
                "Positive sizes/counts and nonnegative seed required."
            )
        start = time.perf_counter()
        paths = scan_files(args.path, args.ext)
        first = sequential(paths, args.size, args.seed)
        serial_seconds = time.perf_counter() - start
        start = time.perf_counter()
        second = parallel(args.path, args.ext, args.size, args.seed,
                          args.readers, args.workers)
        parallel_seconds = time.perf_counter() - start
        identical = bool(np.array_equal(first, second))
        if not identical:
            raise PrepareError("Sequential and parallel arrays differ.")
        save_array(second, args.output)
        report = {
            "files": len(paths), "images_after_augmentation": len(second),
            "array_shape": list(second.shape), "reader_threads": args.readers,
            "worker_processes": args.workers,
            "sequential_seconds": round(serial_seconds, 6),
            "parallel_seconds": round(parallel_seconds, 6),
            "speedup": round(serial_seconds / max(parallel_seconds, 1e-12), 4),
            "results_identical": identical,
        }
        output = Path(args.report)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"Report: {output}; array: {args.output}")
        return 0
    except (PrepareError, OSError, ValueError, MemoryError) as error:
        logging.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

