"""Simple preprocessing helpers for supervised embedding alignment."""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .alignment import normalize_rows
from .dictionary_loader import BilingualPair
from .embedding_loader import EmbeddingTable


def build_training_matrices(
    pairs: Sequence[BilingualPair],
    source_embeddings: EmbeddingTable,
    target_embeddings: EmbeddingTable,
) -> tuple[np.ndarray, np.ndarray]:
    """Create normalized source and target matrices from bilingual pairs."""
    if not pairs:
        raise ValueError("at least one bilingual training pair is required")

    source = np.stack([source_embeddings.vector(pair.source) for pair in pairs])
    target = np.stack([target_embeddings.vector(pair.target) for pair in pairs])
    return (
        normalize_rows(source).astype(np.float32),
        normalize_rows(target).astype(np.float32),
    )


def group_gold_translations(
    pairs: Sequence[BilingualPair],
) -> dict[str, tuple[str, ...]]:
    """Group every valid English translation under its Albanian query word."""
    grouped: defaultdict[str, set[str]] = defaultdict(set)
    for pair in pairs:
        grouped[pair.source].add(pair.target)
    return {
        source: tuple(sorted(targets))
        for source, targets in sorted(grouped.items())
    }
