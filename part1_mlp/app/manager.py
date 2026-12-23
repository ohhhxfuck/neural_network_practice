"""CSV loading, train/test splitting and feature standardization."""

from pathlib import Path
import csv

import numpy as np

from .exceptions import FileAccessError, MismatchedDataError


class DatasetManager:
    """Load binary-classification data and fit scaling on train only."""

    def __init__(self):
        self.features = None
        self.labels = None
        self.train_x = self.test_x = None
        self.train_y = self.test_y = None
        self.mean = self.scale = None

    @staticmethod
    def read_csv(path):
        """Read headers and numeric observations from a CSV."""
        try:
            with Path(path).open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader, None)
                if not header:
                    raise MismatchedDataError("CSV has no header.")
                rows = list(reader)
                if not rows or any(len(row) != len(header) for row in rows):
                    raise MismatchedDataError(
                        "CSV is empty or has ragged rows."
                    )
                array = np.asarray(rows, dtype=float)
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            raise FileAccessError(f"Cannot read CSV: {error}") from error
        if not np.isfinite(array).all():
            raise MismatchedDataError("CSV contains NaN or infinity.")
        return array

    def load(self, path, train_ratio=0.8, seed=42):
        """Load CSV with a final binary label column and split reproducibly."""
        array = self.read_csv(path)
        if array.shape[0] < 2 or array.shape[1] < 2:
            raise MismatchedDataError(
                "Need at least two rows and two columns."
            )
        if not 0 < train_ratio < 1:
            raise MismatchedDataError("Train ratio must be between 0 and 1.")
        labels = array[:, -1:]
        if not np.isin(labels, [0, 1]).all():
            raise MismatchedDataError("The last column must contain 0 or 1.")
        order = np.random.default_rng(seed).permutation(len(array))
        split = min(max(int(len(array) * train_ratio), 1), len(array) - 1)
        train, test = order[:split], order[split:]
        self.features, self.labels = array[:, :-1], labels
        raw_train = self.features[train]
        self.mean = raw_train.mean(axis=0)
        self.scale = raw_train.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        self.train_x = self.normalize(raw_train)
        self.test_x = self.normalize(self.features[test])
        self.train_y, self.test_y = labels[train], labels[test]
        return self

    def normalize(self, features):
        """Apply train-set mean and standard deviation to feature rows."""
        features = np.asarray(features, dtype=float)
        if self.mean is None or features.shape[-1] != len(self.mean):
            raise MismatchedDataError("Wrong number of features or no scaler.")
        return (features - self.mean) / self.scale
