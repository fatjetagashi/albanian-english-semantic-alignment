from pathlib import Path

import numpy as np
import pytest

from src.embedding_loader import load_fasttext_vectors


def write_vectors(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")


def test_loads_header_vectors_and_normalized_lookup(tmp_path: Path) -> None:
    path = tmp_path / "tiny.vec"
    write_vectors(
        path,
        "3 2\nSHTËPI 1.0 0.0\nlibër 0.0 1.0\nqytet 0.5 0.5\n",
    )

    table = load_fasttext_vectors(path)

    assert table.dimension == 2
    assert table.declared_vocabulary_size == 3
    assert table.words == ("shtëpi", "libër", "qytet")
    assert "Shtëpi" in table
    np.testing.assert_array_equal(table.vector("Shtëpi"), [1.0, 0.0])
    assert table.vectors.dtype == np.float32


def test_respects_max_vocab(tmp_path: Path) -> None:
    path = tmp_path / "tiny.vec"
    write_vectors(path, "3 2\na 1 0\nb 0 1\nc 1 1\n")

    table = load_fasttext_vectors(path, max_vocab=2)

    assert table.words == ("a", "b")
    assert table.vectors.shape == (2, 2)


def test_full_load_rejects_file_shorter_than_header(tmp_path: Path) -> None:
    path = tmp_path / "partial.vec"
    write_vectors(path, "2 2\na 1 0\n")
    with pytest.raises(ValueError, match="declares 2 rows, read 1"):
        load_fasttext_vectors(path)


def test_rejects_wrong_vector_dimension(tmp_path: Path) -> None:
    path = tmp_path / "invalid.vec"
    write_vectors(path, "1 3\nword 1 2\n")

    with pytest.raises(ValueError, match="invalid vector length"):
        load_fasttext_vectors(path)


def test_keeps_first_normalized_duplicate(tmp_path: Path) -> None:
    path = tmp_path / "duplicates.vec"
    write_vectors(path, "2 2\nWORD 1 0\nword 0 1\n")

    table = load_fasttext_vectors(path)

    assert table.words == ("word",)
    np.testing.assert_array_equal(table.vector("word"), [1.0, 0.0])


def test_skips_unicode_whitespace_only_token(tmp_path: Path) -> None:
    path = tmp_path / "whitespace.vec"
    write_vectors(path, "2 2\n\u00a0 0.1 0.2\nword 1.0 0.0\n")

    table = load_fasttext_vectors(path)

    assert table.words == ("word",)

def test_skips_token_with_embedded_unicode_whitespace(tmp_path: Path) -> None:
    path = tmp_path / "embedded-whitespace.vec"
    write_vectors(path, "2 2\nfirst\u00a0second 0.1 0.2\nword 1.0 0.0\n")

    table = load_fasttext_vectors(path)

    assert table.words == ("word",)

