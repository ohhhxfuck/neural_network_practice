"""Regression tests for the three modules; run with unittest."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from part1_mlp.app.exceptions import (
    InvalidLayerSizeError, MismatchedDataError, FileAccessError,
)
from part1_mlp.app.manager import DatasetManager
from part1_mlp.app.models import NeuralNetwork
from part2_prepare.app.scanner import PrepareError, combine, scan_files
from part3_parallel.app.producer_consumer import parallel, sequential


class NetworkTests(unittest.TestCase):
    """Check matrix sizes, derivatives, training and persisted predictions."""

    def test_invalid_input(self):
        """Reject invalid networks, shapes and missing CSV files."""
        with self.assertRaises(InvalidLayerSizeError):
            NeuralNetwork([2, 1])
        with self.assertRaises(MismatchedDataError):
            NeuralNetwork([2, 4, 1]).predict([[1]])
        with self.assertRaises(FileAccessError):
            DatasetManager().load("never_created.csv")

    def test_gradient(self):
        """Compare analytic and numerical gradients for both activations."""
        features = np.array([[0.2, 0.4], [0.7, -0.5]])
        targets = np.array([[1.0], [0.0]])
        for activation in ("relu", "sigmoid"):
            network = NeuralNetwork([2, 4, 1], activation)
            gradients, _ = network.backward(
                *network.forward(features), targets
            )
            for layer, weights in enumerate(network.weights):
                for index in np.ndindex(weights.shape):
                    value = weights[index]
                    step = 1e-5
                    weights[index] = value + step
                    high = network.loss(
                        network.forward(features)[0][-1], targets
                    )
                    weights[index] = value - step
                    low = network.loss(
                        network.forward(features)[0][-1], targets
                    )
                    weights[index] = value
                    self.assertAlmostEqual(
                        gradients[layer][index], (high - low) / (2 * step),
                        places=5
                    )

    def test_training_and_reload(self):
        """Check loss decrease, split and reproducible JSON."""
        manager = DatasetManager().load("data/input/classification.csv", 0.8)
        self.assertEqual(len(manager.train_x), 640)
        self.assertTrue(np.allclose(manager.train_x.mean(axis=0), 0))
        network = NeuralNetwork([2, 8, 1], "relu")
        network.set_scaler(manager.mean, manager.scale)
        history = network.train(
            manager.train_x, manager.train_y, 0.1, 150, 32, verbose=False
        )
        self.assertLess(history[-1], history[0])
        self.assertGreater(network.evaluate(manager.test_x, manager.test_y)[1],
                           0.9)
        with tempfile.TemporaryDirectory() as folder:
            name = Path(folder) / "model.json"
            network.save(name)
            restored = NeuralNetwork.load(name)
            samples = [[0.8, 0.8], [-0.8, 0.8]]
            self.assertTrue(np.array_equal(
                network.predict(samples)[0], restored.predict(samples)[0]
            ))


class PrepareTests(unittest.TestCase):
    """Validate CLI data conversion functions and error paths."""

    def test_convert(self):
        """Check normalized shapes and ranges for images and CSV tables."""
        images = combine(scan_files("data/input/images", ["png"]), 64)
        self.assertEqual(images.shape, (32, 64, 64, 3))
        tables = combine(scan_files("data/input/tables", ["csv"]), 64)
        self.assertEqual(tables.shape, (40, 3))
        for array in (images, tables):
            self.assertEqual(array.dtype, np.float32)
            self.assertGreaterEqual(float(array.min()), 0)
            self.assertLessEqual(float(array.max()), 1)

    def test_no_files(self):
        """Report when the requested extension has no corresponding files."""
        with self.assertRaises(PrepareError):
            scan_files("data/input/images", ["missing"])


class ParallelTests(unittest.TestCase):
    """Validate asynchronous pipeline against its sequential reference."""

    def test_equal(self):
        """Require equal arrays and four outputs per original image."""
        path = "data/input/images"
        files = scan_files(path, ["png"])
        serial = sequential(files, 32, 42)
        concurrent = parallel(path, ["png"], 32, 42, 2, 2)
        self.assertEqual(concurrent.shape, (128, 32, 32, 3))
        self.assertTrue(np.array_equal(serial, concurrent))

    def test_bad_image(self):
        """A damaged image should fail without hanging reader threads."""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "bad.png").write_text("not an image")
            with self.assertRaises(PrepareError):
                parallel(folder, ["png"], 32, 42, 2, 2)


if __name__ == "__main__":
    unittest.main()

