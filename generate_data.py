"""Generate deterministic, synthetic datasets for all three parts."""

from pathlib import Path
import csv

import numpy as np
from PIL import Image


def main():
    """Generate an XOR-like CSV and color images of geometric patterns."""
    root = Path(__file__).resolve().parent
    data = root / "data" / "input"
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    features = rng.uniform(-1, 1, size=(800, 2))
    labels = (features[:, 0] * features[:, 1] > 0).astype(int)
    with (data / "classification.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["feature_1", "feature_2", "target"])
        writer.writerows(
            [f"{row[0]:.6f}", f"{row[1]:.6f}", int(label)]
            for row, label in zip(features, labels)
        )
    with (data / "prediction.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["feature_1", "feature_2"])
        writer.writerows([[0.8, 0.8], [-0.8, 0.8], [-0.8, -0.8], [0.8, -0.8]])
    tables = data / "tables"
    tables.mkdir(exist_ok=True)
    for index in range(2):
        with (tables / f"table_{index}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["height", "width", "brightness"])
            writer.writerows(rng.integers(10, 250, size=(20, 3)))
    for index in range(32):
        folder = data / "images" / f"group_{index % 2}"
        folder.mkdir(parents=True, exist_ok=True)
        pixels = np.zeros((96, 96, 3), dtype=np.uint8)
        row, col = np.indices((96, 96))
        pixels[:, :, 0] = (row * 2 + index * 6) % 256
        pixels[:, :, 1] = (col * 2 + index * 8) % 256
        pixels[:, :, 2] = ((row + col) * 2 + index * 4) % 256
        Image.fromarray(pixels).save(folder / f"sample_{index:02}.png")
    print("Created: 800 labeled rows, 4 prediction rows, "
          "2 CSV tables, 32 images.")


if __name__ == "__main__":
    main()
