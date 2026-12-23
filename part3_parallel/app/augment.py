"""Deterministic CPU image augmentation."""

import numpy as np


def augment(task):
    """Return index and original, rotated, flipped and noisy views."""
    index, image, seed = task
    random = np.random.default_rng(seed + index)
    rotated = np.rot90(image, axes=(0, 1))
    flipped = np.flip(image, axis=1)
    noise = random.normal(0, 0.035, image.shape).astype(np.float32)
    noisy = np.clip(image + noise, 0, 1)
    return index, np.stack((image, rotated, flipped, noisy)).astype(np.float32)
