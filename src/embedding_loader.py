"""Load frequency-ordered fastText vectors from the official text format."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .text import normalize_token


@dataclass(slots=True)
class EmbeddingTable:
    """An in-memory vocabulary and its dense embedding matrix."""

    words: tuple[str, ...]
    vectors: np.ndarray
    word_to_index: dict[str, int]
    declared_vocabulary_size: int
    dimension: int

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2:
            raise ValueError("vectors must be a two-dimensional matrix")
        if self.vectors.shape != (len(self.words), self.dimension):
            raise ValueError("vocabulary and vector matrix shapes do not match")
        if len(self.word_to_index) != len(self.words):
            raise ValueError("word index must contain every vocabulary item exactly once")

    def __len__(self) -> int:
        return len(self.words)

    def __contains__(self, word: str) -> bool:
        return normalize_token(word) in self.word_to_index

    def vector(self, word: str) -> np.ndarray:
        """Return one vector, accepting non-normalized query casing."""
        normalized = normalize_token(word)
        try:
            return self.vectors[self.word_to_index[normalized]]
        except KeyError as error:
            raise KeyError(f"word is not in the embedding vocabulary: {word!r}") from error


def load_fasttext_vectors(
    path: str | Path,
    *,
    max_vocab: int | None = None,
) -> EmbeddingTable:
    """Load a fastText ``.vec`` file into a compact float32 matrix.

    The expected first line is ``<vocabulary_size> <dimension>``. Duplicate
    tokens created by Unicode normalization or case folding keep their first,
    therefore most frequent, occurrence.
    """
    vector_path = Path(path)
    if max_vocab is not None and max_vocab < 1:
        raise ValueError("max_vocab must be a positive integer")

    words: list[str] = []
    vectors: list[np.ndarray] = []
    seen: set[str] = set()

    with vector_path.open(encoding="utf-8") as vector_file:
        header = vector_file.readline().split()
        if len(header) != 2:
            raise ValueError(f"invalid fastText header in {vector_path}")

        try:
            declared_vocabulary_size, dimension = map(int, header)
        except ValueError as error:
            raise ValueError(f"non-numeric fastText header in {vector_path}") from error

        if declared_vocabulary_size < 1 or dimension < 1:
            raise ValueError("fastText header values must be positive")

        raw_rows = 0
        for line_number, line in enumerate(vector_file, start=2):
            if max_vocab is not None and len(words) >= max_vocab:
                break

            raw_rows += 1
            fields = line.rstrip().split()
            if not fields:
                continue
            # Official fastText files can contain a vocabulary item made only
            # of Unicode whitespace (for example NBSP). Splitting removes that
            # token and leaves exactly ``dimension`` numeric fields. It cannot
            # be queried meaningfully after normalization, so skip it.
            if len(fields) == dimension and line[0].isspace():
                continue
            if len(fields) < dimension + 1:
                raise ValueError(
                    f"invalid vector length at {vector_path}:{line_number}; "
                    f"expected {dimension}, received at most {len(fields) - 1}"
                )

            word_fields = fields[:-dimension]
            if len(word_fields) != 1:
                # A few official entries contain embedded Unicode whitespace.
                # They cannot match a one-token bilingual dictionary entry.
                continue

            word = normalize_token(word_fields[0])
            if not word or word in seen:
                continue

            try:
                vector = np.asarray(fields[-dimension:], dtype=np.float32)
            except ValueError as error:
                raise ValueError(
                    f"non-numeric vector value at {vector_path}:{line_number}"
                ) from error
            if not np.all(np.isfinite(vector)):
                raise ValueError(f"non-finite vector at {vector_path}:{line_number}")

            seen.add(word)
            words.append(word)
            vectors.append(vector)

    if max_vocab is None and raw_rows != declared_vocabulary_size:
        raise ValueError(
            f"fastText header declares {declared_vocabulary_size} rows, read {raw_rows}"
        )
    if not vectors:
        raise ValueError(f"no embeddings were loaded from {vector_path}")

    matrix = np.stack(vectors).astype(np.float32, copy=False)
    vocabulary = tuple(words)
    return EmbeddingTable(
        words=vocabulary,
        vectors=matrix,
        word_to_index={word: index for index, word in enumerate(vocabulary)},
        declared_vocabulary_size=declared_vocabulary_size,
        dimension=dimension,
    )
