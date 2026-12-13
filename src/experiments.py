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


def split_pairs_by_source(
    pairs: Sequence[BilingualPair],
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[tuple[BilingualPair, ...], tuple[BilingualPair, ...]]:
    """Create a deterministic validation split without shared source words."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not pairs:
        raise ValueError("at least one bilingual pair is required")

    sources = sorted({pair.source for pair in pairs})
    if len(sources) < 2:
        raise ValueError("at least two unique source words are required")

    order = np.random.default_rng(seed).permutation(len(sources))
    validation_count = round(len(sources) * validation_fraction)
    validation_count = min(max(validation_count, 1), len(sources) - 1)
    validation_sources = {sources[int(index)] for index in order[:validation_count]}

    training_pairs = tuple(
        pair for pair in pairs if pair.source not in validation_sources
    )
    validation_pairs = tuple(
        pair for pair in pairs if pair.source in validation_sources
    )
    return training_pairs, validation_pairs
