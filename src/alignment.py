"""Core operations for aligning two monolingual embedding spaces."""

from collections.abc import Sequence

import numpy as np


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Return a copy of a matrix with every row normalized to unit length."""
    matrix = np.asarray(vectors)
    if not np.issubdtype(matrix.dtype, np.floating):
        matrix = matrix.astype(float)

    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("vectors must be a non-empty two-dimensional matrix")

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)):
        raise ValueError("embedding norms must be finite")
    if np.any(norms == 0):
        raise ValueError("embedding vectors must not contain zero vectors")

    return matrix / norms


def prepare_vectors(vectors: np.ndarray, *, center: bool = False) -> np.ndarray:
    """Normalize lengths; optionally subtract the language mean and normalize again.

    Call once on the whole retained vocabulary of each language, before fitting
    or querying. The mean uses unlabeled vectors, never dictionary answers.
    """
    normalized = normalize_rows(vectors)
    if center:
        normalized = normalize_rows(normalized - normalized.mean(axis=0))
    return normalized


def learn_orthogonal_mapping(
    source_vectors: np.ndarray,
    target_vectors: np.ndarray,
) -> np.ndarray:
    """Learn an orthogonal mapping from the source to the target space."""
    source = normalize_rows(source_vectors)
    target = normalize_rows(target_vectors)

    if source.shape != target.shape:
        raise ValueError("source and target matrices must have the same shape")

    left, _, right_transposed = np.linalg.svd(source.T @ target)
    return left @ right_transposed


def align_vectors(vectors: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """Transform source-language vectors into the target-language space."""
    return normalize_rows(vectors) @ mapping


def nearest_neighbor(
    query_vector: np.ndarray,
    candidate_vectors: np.ndarray,
    candidate_words: Sequence[str],
) -> tuple[str, float]:
    """Return the target word with the highest cosine similarity."""
    candidates = normalize_rows(candidate_vectors)
    query = normalize_rows(np.asarray(query_vector).reshape(1, -1))[0]

    if len(candidate_words) != len(candidates):
        raise ValueError("candidate words and vectors must have equal lengths")

    similarities = candidates @ query
    best_index = int(np.argmax(similarities))
    return candidate_words[best_index], float(similarities[best_index])
