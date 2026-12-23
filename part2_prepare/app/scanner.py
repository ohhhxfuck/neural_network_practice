"""Recursive scanning, image loading and normalization."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "gif", "webp"}


class PrepareError(Exception):
    """Report a data scanning or conversion failure."""


def scan_files(path, extensions):
    """Return files found recursively by case-insensitive suffix."""
    base = Path(path)
    if not base.is_dir():
        raise PrepareError(f"Directory does not exist: {base}")
    accepted = {item.lower().lstrip(".")
                for ext in extensions for item in ext.split(",")}
    try:
        paths = sorted(
            item for item in base.rglob("*")
            if item.is_file() and item.suffix.lower().lstrip(".") in accepted
        )
    except OSError as error:
        raise PrepareError(f"Cannot scan directory: {error}") from error
    if not paths:
        raise PrepareError("No matching files found.")
    return paths


def read_image(path, size):
    """Load image as resized RGB float32 array in [0, 1]."""
    if size <= 0:
        raise PrepareError("Image size must be positive.")
    try:
        with Image.open(path) as image:
            image = image.convert("RGB").resize((size, size))
            return np.asarray(image, dtype=np.float32) / 255.0
    except (OSError, ValueError, UnidentifiedImageError) as error:
        raise PrepareError(f"Cannot read image {path}: {error}") from error


def read_table(path):
    """Read a numeric CSV with a header and return header plus float32 rows."""
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            header = next(reader, None)
            rows = list(reader)
        if (not header or not rows
                or any(len(row) != len(header) for row in rows)):
            raise PrepareError(f"Empty or inconsistent CSV: {path}")
        array = np.asarray(rows, dtype=np.float32)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        raise PrepareError(f"Cannot read CSV {path}: {error}") from error
    if not np.isfinite(array).all():
        raise PrepareError(f"Non-finite data in {path}")
    return header, array


def combine(paths, size):
    """Combine homogeneous images or CSV files and normalize the result."""
    suffixes = {path.suffix.lower().lstrip(".") for path in paths}
    if suffixes <= IMAGE_EXTENSIONS:
        return np.stack([read_image(path, size) for path in paths])
    if suffixes == {"csv"}:
        tables = [read_table(path) for path in paths]
        if any(header != tables[0][0] for header, _ in tables):
            raise PrepareError("CSV headers must agree.")
        rows = np.concatenate([table for _, table in tables], axis=0)
        low, high = rows.min(axis=0), rows.max(axis=0)
        span = high - low
        span[span == 0] = 1
        return (rows - low) / span
    raise PrepareError("Prepare images and CSV tables in separate commands.")


def save_array(array, output):
    """Create parent directories and save array to an exact .npy path."""
    path = Path(output)
    if path.suffix.lower() != ".npy":
        raise PrepareError("Output filename must end in .npy.")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            np.save(file, array, allow_pickle=False)
    except OSError as error:
        raise PrepareError(f"Cannot write {path}: {error}") from error
    return path
