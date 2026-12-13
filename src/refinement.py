"""Build pseudo-dictionaries for supervised Procrustes refinement."""

from collections.abc import Sequence

import numpy as np

from .alignment import normalize_rows
from .dictionary_loader import BilingualPair
from .evaluation import compute_csls_candidate_density


def build_mutual_csls_dictionary(
    source_words: Sequence[str],
    source_vectors: np.ndarray,
    target_words: Sequence[str],
    target_vectors: np.ndarray,
    *,
    neighbors: int = 10,
    batch_size: int = 64,
) -> tuple[BilingualPair, ...]:
    """Create deterministic mutual-nearest pseudo-pairs with CSLS scoring."""
    if neighbors < 1:
        raise ValueError("neighbors must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(source_words) != len(source_vectors):
        raise ValueError("source words and vectors must have equal lengths")
    if len(target_words) != len(target_vectors):
        raise ValueError("target words and vectors must have equal lengths")
    if len(set(source_words)) != len(source_words):
        raise ValueError("source words must be unique")
    if len(set(target_words)) != len(target_words):
        raise ValueError("target words must be unique")

    source = normalize_rows(source_vectors).astype(np.float32, copy=False)
    target = normalize_rows(target_vectors).astype(np.float32, copy=False)
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target vectors must share a dimension")
    if neighbors > min(len(source), len(target)):
        raise ValueError("neighbors cannot exceed the source or target count")

    source_density = compute_csls_candidate_density(
        target,
        source,
        neighbors=neighbors,
        batch_size=batch_size,
    )
    target_density = compute_csls_candidate_density(
        source,
        target,
        neighbors=neighbors,
        batch_size=batch_size,
    )

    source_to_target = np.empty(len(source), dtype=np.int64)
    target_to_source_scores = np.full(len(target), -np.inf, dtype=np.float32)
    target_to_source = np.full(len(target), -1, dtype=np.int64)
    target_indices = np.arange(len(target))

    for batch_start in range(0, len(source), batch_size):
        batch_end = min(batch_start + batch_size, len(source))
        similarities = source[batch_start:batch_end] @ target.T

        # The source-side density is constant per row and does not affect
        # source-to-target argmax. The target-side density is constant per
        # column and does not affect target-to-source argmax.
        source_to_target[batch_start:batch_end] = np.argmax(
            2.0 * similarities - target_density[np.newaxis, :],
            axis=1,
        )
        reverse_scores = (
            2.0 * similarities - source_density[batch_start:batch_end, np.newaxis]
        )
        local_source = np.argmax(reverse_scores, axis=0)
        local_scores = reverse_scores[local_source, target_indices]
        improve = local_scores > target_to_source_scores
        target_to_source_scores[improve] = local_scores[improve]
        target_to_source[improve] = batch_start + local_source[improve]

    return tuple(
        BilingualPair(source_words[source_index], target_words[target_index])
        for source_index, target_index in enumerate(source_to_target)
        if target_to_source[target_index] == source_index
    )
