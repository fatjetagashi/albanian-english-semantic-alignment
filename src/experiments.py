"""Helpers for reproducible alignment experiments."""

from collections.abc import Sequence

import numpy as np

from .dictionary_loader import BilingualPair


def nested_training_subsets(
    pairs: Sequence[BilingualPair],
    sizes: Sequence[int],
    *,
    seed: int = 42,
) -> dict[int, tuple[BilingualPair, ...]]:
    """Return deterministic, randomly ordered, nested training subsets."""
    requested_sizes = tuple(sizes)
    if not requested_sizes:
        raise ValueError("at least one training size is required")
    if len(set(requested_sizes)) != len(requested_sizes):
        raise ValueError("training sizes must be unique")
    if any(size < 1 or size > len(pairs) for size in requested_sizes):
        raise ValueError(f"training sizes must be between 1 and {len(pairs)}")

    order = np.random.default_rng(seed).permutation(len(pairs))
    return {
        size: (
            tuple(pairs)
            if size == len(pairs)
            else tuple(pairs[int(index)] for index in order[:size])
        )
        for size in sorted(requested_sizes)
    }
