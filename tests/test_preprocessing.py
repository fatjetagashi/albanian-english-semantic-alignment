import numpy as np
import pytest

from src.dictionary_loader import BilingualPair
from src.embedding_loader import EmbeddingTable
from src.preprocessing import build_training_matrices, group_gold_translations


def embedding_table(
    words: tuple[str, ...], vectors: list[list[float]]
) -> EmbeddingTable:
    matrix = np.asarray(vectors, dtype=np.float32)
    return EmbeddingTable(
        words=words,
        vectors=matrix,
        word_to_index={word: index for index, word in enumerate(words)},
        declared_vocabulary_size=len(words),
        dimension=matrix.shape[1],
    )


def test_build_training_matrices_returns_normalized_aligned_rows() -> None:
    source = embedding_table(("shtëpi", "libër"), [[3, 4], [0, 2]])
    target = embedding_table(("house", "book"), [[6, 8], [2, 0]])
    pairs = [BilingualPair("shtëpi", "house"), BilingualPair("libër", "book")]

    source_matrix, target_matrix = build_training_matrices(pairs, source, target)

    assert source_matrix.shape == (2, 2)
    assert target_matrix.shape == (2, 2)
    assert source_matrix.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(source_matrix, axis=1), 1.0)
    np.testing.assert_allclose(np.linalg.norm(target_matrix, axis=1), 1.0)


def test_group_gold_translations_preserves_multiple_valid_answers() -> None:
    pairs = [
        BilingualPair("bankë", "bank"),
        BilingualPair("bankë", "bench"),
        BilingualPair("shtëpi", "house"),
    ]

    grouped = group_gold_translations(pairs)

    assert grouped == {
        "bankë": ("bank", "bench"),
        "shtëpi": ("house",),
    }


def test_build_training_matrices_requires_pairs() -> None:
    table = embedding_table(("word",), [[1, 0]])

    with pytest.raises(ValueError, match="at least one"):
        build_training_matrices([], table, table)
