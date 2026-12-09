import numpy as np
import pytest

from src.alignment import (
    align_vectors,
    learn_orthogonal_mapping,
    nearest_neighbor,
    normalize_rows,
)


def test_normalize_rows_produces_unit_vectors() -> None:
    normalized = normalize_rows(np.array([[3.0, 4.0], [5.0, 12.0]]))

    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), 1.0)


def test_normalize_rows_preserves_float32_for_large_embedding_tables() -> None:
    normalized = normalize_rows(np.array([[3.0, 4.0]], dtype=np.float32))

    assert normalized.dtype == np.float32


def test_normalize_rows_rejects_zero_vector() -> None:
    with pytest.raises(ValueError, match="zero vectors"):
        normalize_rows(np.array([[0.0, 0.0]]))


def test_mapping_recovers_known_rotation() -> None:
    source = np.array(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]]
    )
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    target = source @ rotation

    mapping = learn_orthogonal_mapping(source, target)
    aligned = align_vectors(source, mapping)

    np.testing.assert_allclose(mapping.T @ mapping, np.eye(2), atol=1e-7)
    np.testing.assert_allclose(aligned, normalize_rows(target), atol=1e-7)


def test_nearest_neighbor_returns_best_cosine_match() -> None:
    word, similarity = nearest_neighbor(
        np.array([1.0, 0.0]),
        np.array([[0.0, 1.0], [1.0, 0.0]]),
        ["book", "house"],
    )

    assert word == "house"
    assert similarity == pytest.approx(1.0)
