"""A fully connected multilayer perceptron implemented with NumPy."""

import json
from pathlib import Path

import numpy as np

from .exceptions import (
    FileAccessError, InvalidInputError, InvalidLayerSizeError,
    MismatchedDataError,
)


class NeuralNetwork:
    """Binary classifier with configurable activation and layer sizes."""

    def __init__(self, sizes, activation="relu", seed=42):
        if (len(sizes) < 3 or any(type(n) is not int or n <= 0 for n in sizes)
                or sizes[-1] != 1):
            raise InvalidLayerSizeError(
                "Use positive sizes: input, hidden layer(s), one output."
            )
        if activation not in ("relu", "sigmoid"):
            raise InvalidInputError("Choose relu or sigmoid.")
        self.sizes = list(sizes)
        self.activation = activation
        self.rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for n_input, n_output in zip(sizes[:-1], sizes[1:]):
            scale = np.sqrt((2 if activation == "relu" else 1) / n_input)
            self.weights.append(
                self.rng.normal(0, scale, size=(n_input, n_output))
            )
            self.biases.append(np.zeros((1, n_output)))
        self.history = []
        self.mean = np.zeros(sizes[0])
        self.scale = np.ones(sizes[0])

    @staticmethod
    def sigmoid(values):
        """Return a numerically stable logistic sigmoid."""
        return 1 / (1 + np.exp(-np.clip(values, -500, 500)))

    def set_activation(self, activation):
        """Change hidden activation without changing parameters."""
        if activation not in ("relu", "sigmoid"):
            raise InvalidInputError("Choose relu or sigmoid.")
        self.activation = activation

    def set_scaler(self, mean, scale):
        """Store normalization parameters for predicting on raw inputs."""
        mean, scale = np.asarray(mean), np.asarray(scale)
        if (mean.shape != (self.sizes[0],) or scale.shape != mean.shape
                or not np.isfinite(mean).all() or not np.isfinite(scale).all()
                or np.any(scale <= 0)):
            raise MismatchedDataError("Invalid scaler or input dimensions.")
        self.mean, self.scale = mean.copy(), scale.copy()

    def _features(self, features):
        features = np.asarray(features, dtype=float)
        if (features.ndim != 2 or features.shape[1] != self.sizes[0]
                or len(features) == 0 or not np.isfinite(features).all()):
            raise MismatchedDataError("Wrong input shape or non-finite value.")
        return features

    def _labels(self, labels, size):
        labels = np.asarray(labels, dtype=float).reshape(-1, 1)
        if len(labels) != size or not np.isin(labels, [0, 1]).all():
            raise MismatchedDataError("Expected one binary label per row.")
        return labels

    def forward(self, features):
        """Return activation and preactivation lists for input features."""
        activations, linear = [self._features(features)], []
        pairs = zip(self.weights, self.biases)
        for index, (weights, bias) in enumerate(pairs):
            net_input = activations[-1] @ weights + bias
            linear.append(net_input)
            if index == len(self.weights) - 1 or self.activation == "sigmoid":
                activated = self.sigmoid(net_input)
            else:
                activated = np.maximum(0, net_input)
            activations.append(activated)
        return activations, linear

    @staticmethod
    def loss(probability, labels):
        """Return mean binary cross-entropy, clipped away from log(0)."""
        probability = np.clip(probability, 1e-12, 1 - 1e-12)
        return float(-np.mean(labels * np.log(probability)
                              + (1 - labels) * np.log(1 - probability)))

    def backward(self, activations, linear, labels):
        """Return gradients of weights and biases using the chain rule."""
        labels = self._labels(labels, len(activations[0]))
        delta = (activations[-1] - labels) / len(labels)
        grad_weights = [None] * len(self.weights)
        grad_biases = [None] * len(self.biases)
        for index in reversed(range(len(self.weights))):
            grad_weights[index] = activations[index].T @ delta
            grad_biases[index] = delta.sum(axis=0, keepdims=True)
            if index:
                if self.activation == "relu":
                    derivative = linear[index - 1] > 0
                else:
                    hidden = activations[index]
                    derivative = hidden * (1 - hidden)
                delta = (delta @ self.weights[index].T) * derivative
        return grad_weights, grad_biases

    def train(self, features, labels, rate, epochs, batch_size, verbose=True):
        """Train shuffled mini-batches and return per-epoch loss history."""
        features = self._features(features)
        labels = self._labels(labels, len(features))
        if (not np.isfinite(rate) or rate <= 0 or epochs <= 0
                or batch_size <= 0):
            raise InvalidInputError("Rate, epochs and batch size must be > 0.")
        for epoch in range(1, epochs + 1):
            indices = self.rng.permutation(len(features))
            for start in range(0, len(features), batch_size):
                batch = indices[start:start + batch_size]
                grads = self.backward(
                    *self.forward(features[batch]), labels[batch]
                )
                for index in range(len(self.weights)):
                    self.weights[index] -= rate * grads[0][index]
                    self.biases[index] -= rate * grads[1][index]
            loss = self.loss(self.forward(features)[0][-1], labels)
            if not np.isfinite(loss):
                raise InvalidInputError("Training diverged; reduce the rate.")
            self.history.append(loss)
            if verbose and (epoch == 1 or epoch == epochs
                            or epoch % max(1, epochs // 5) == 0):
                print(f"Epoch {epoch:>4}/{epochs}: loss={loss:.6f}")
        return self.history

    def predict(self, features):
        """Return probabilities and thresholded labels for raw feature rows."""
        features = (self._features(features) - self.mean) / self.scale
        probability = self.forward(features)[0][-1]
        return probability, (probability >= 0.5).astype(int)

    def evaluate(self, features, labels):
        """Return test loss and accuracy for normalized feature rows."""
        probability = self.forward(features)[0][-1]
        labels = self._labels(labels, len(probability))
        accuracy = float(np.mean((probability >= 0.5) == labels))
        return self.loss(probability, labels), accuracy

    def save(self, path):
        """Save parameters, activation, scaler and training history to JSON."""
        payload = {
            "sizes": self.sizes, "activation": self.activation,
            "weights": [value.tolist() for value in self.weights],
            "biases": [value.tolist() for value in self.biases],
            "mean": self.mean.tolist(), "scale": self.scale.tolist(),
            "history": self.history,
        }
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as error:
            raise FileAccessError(f"Cannot save model: {error}") from error

    @classmethod
    def load(cls, path):
        """Reconstruct a model from validated JSON parameters."""
        try:
            obj = json.loads(Path(path).read_text(encoding="utf-8"))
            net = cls(obj["sizes"], obj["activation"])
            weights = [np.asarray(item, dtype=float)
                       for item in obj["weights"]]
            biases = [np.asarray(item, dtype=float) for item in obj["biases"]]
            for expected, actual in ((net.weights, weights),
                                     (net.biases, biases)):
                if len(expected) != len(actual) or any(
                    e.shape != a.shape or not np.isfinite(a).all()
                    for e, a in zip(expected, actual)
                ):
                    raise MismatchedDataError("Invalid shapes in model file.")
            net.weights, net.biases = weights, biases
            net.set_scaler(obj["mean"], obj["scale"])
            net.history = [float(value) for value in obj["history"]]
            if not np.isfinite(net.history).all():
                raise MismatchedDataError("Invalid loss history.")
            return net
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise FileAccessError(f"Cannot load model: {error}") from error
