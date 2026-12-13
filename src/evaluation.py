"""Evaluate Albanian-to-English word translation retrieval."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .alignment import normalize_rows


@dataclass(frozen=True, slots=True)
class RetrievalPrediction:
    """Top candidates and the first correct rank for one source word."""

    source: str
    gold: tuple[str, ...]
    predicted: tuple[str, ...]
    best_gold_rank: int


@dataclass(frozen=True, slots=True)
class RetrievalEvaluation:
    """Aggregate bilingual lexicon induction metrics."""

    precision_at_1: float
    precision_at_5: float
    mean_reciprocal_rank: float
    predictions: tuple[RetrievalPrediction, ...]

    @property
    def query_count(self) -> int:
        return len(self.predictions)


def _candidate_neighborhood_density(
    source_reference_vectors: np.ndarray,
    candidate_vectors: np.ndarray,
    *,
    neighbors: int,
    batch_size: int,
) -> np.ndarray:
    """Compute each target's mean similarity to its nearest source references."""
    density = np.empty(len(candidate_vectors), dtype=np.float32)
    first_neighbor = len(source_reference_vectors) - neighbors
    for start in range(0, len(candidate_vectors), batch_size):
        block = candidate_vectors[start:start + batch_size]
        scores = block @ source_reference_vectors.T
        scores.partition(first_neighbor, axis=1)
        density[start:start + len(block)] = scores[:, first_neighbor:].mean(axis=1)
    return density


def compute_csls_candidate_density(
    source_reference_vectors: np.ndarray,
    candidate_vectors: np.ndarray,
    *,
    neighbors: int = 10,
    batch_size: int = 64,
) -> np.ndarray:
    """Return the CSLS source-neighborhood density for every target candidate."""
    if neighbors < 1:
        raise ValueError("neighbors must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    references = normalize_rows(source_reference_vectors).astype(
        np.float32,
        copy=False,
    )
    candidates = normalize_rows(candidate_vectors).astype(np.float32, copy=False)
    if references.shape[1] != candidates.shape[1]:
        raise ValueError("source references and candidates must share a dimension")
    if neighbors > len(references) or neighbors > len(candidates):
        raise ValueError("neighbors cannot exceed the reference or candidate count")

    return _candidate_neighborhood_density(
        references,
        candidates,
        neighbors=neighbors,
        batch_size=batch_size,
    )


def top_candidate_indices(scores: np.ndarray, count: int = 5) -> np.ndarray:
    """Highest scores in descending order, resolving ties by vocabulary order."""
    count = min(count, len(scores))
    if count < 1:
        raise ValueError("a positive count and non-empty scores are required")
    threshold = np.partition(scores, -count)[-count]
    above = np.flatnonzero(scores > threshold)
    ties = np.flatnonzero(scores == threshold)[:count - len(above)]
    return np.concatenate((above[np.argsort(-scores[above], kind="stable")], ties))


def evaluate_translation_retrieval(
    query_words: Sequence[str],
    aligned_query_vectors: np.ndarray,
    candidate_words: Sequence[str],
    candidate_vectors: np.ndarray,
    gold_translations: Mapping[str, Sequence[str]],
    *,
    batch_size: int = 64,
    scoring: str = "cosine",
    source_reference_vectors: np.ndarray | None = None,
    csls_neighbors: int = 10,
    spelling_bonus: float = 0.0,
    csls_candidate_density: np.ndarray | None = None,
) -> RetrievalEvaluation:
    """Calculate exact ranks; an optional bonus rewards identical word spelling.

    A precomputed CSLS density can be reused when only the bonus changes.
    Neither ranking adjustment consults the gold translations.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if scoring not in {"cosine", "csls"}:
        raise ValueError("scoring must be 'cosine' or 'csls'")
    if csls_neighbors < 1:
        raise ValueError("csls_neighbors must be positive")
    if not np.isfinite(spelling_bonus) or spelling_bonus < 0:
        raise ValueError("spelling_bonus must be finite and nonnegative")
    if len(query_words) == 0:
        raise ValueError("at least one query is required")
    if len(set(query_words)) != len(query_words):
        raise ValueError("query words must be unique")
    if len(query_words) != len(aligned_query_vectors):
        raise ValueError("query words and vectors must have equal lengths")
    if len(candidate_words) != len(candidate_vectors):
        raise ValueError("candidate words and vectors must have equal lengths")
    if len(set(candidate_words)) != len(candidate_words):
        raise ValueError("candidate words must be unique")

    queries = normalize_rows(aligned_query_vectors).astype(np.float32, copy=False)
    candidates = normalize_rows(candidate_vectors).astype(np.float32, copy=False)
    candidate_density = None
    if scoring == "csls":
        if source_reference_vectors is None:
            raise ValueError("CSLS scoring requires source_reference_vectors")
        references = normalize_rows(source_reference_vectors).astype(
            np.float32,
            copy=False,
        )
        if references.shape[1] != candidates.shape[1]:
            raise ValueError("source references and candidates must share a dimension")
        effective_neighbors = min(csls_neighbors, len(references), len(candidates))
        if csls_candidate_density is None:
            candidate_density = _candidate_neighborhood_density(
                references,
                candidates,
                neighbors=effective_neighbors,
                batch_size=batch_size,
            )
        else:
            candidate_density = np.asarray(csls_candidate_density)
            if candidate_density.shape != (len(candidates),) or not np.all(
                np.isfinite(candidate_density)
            ):
                raise ValueError("CSLS density must have one finite value per candidate")

    candidate_index = {word: index for index, word in enumerate(candidate_words)}
    top_count = min(5, len(candidate_words))
    predictions: list[RetrievalPrediction] = []

    for batch_start in range(0, len(query_words), batch_size):
        batch_end = min(batch_start + batch_size, len(query_words))
        similarities = queries[batch_start:batch_end] @ candidates.T
        if scoring == "csls":
            similarities *= 2.0
            similarities -= candidate_density

        for row_index, source in enumerate(query_words[batch_start:batch_end]):
            scores = similarities[row_index]
            if source in candidate_index:
                scores[candidate_index[source]] += spelling_bonus
            gold = tuple(gold_translations.get(source, ()))
            if not gold:
                raise ValueError(f"no gold translation for query: {source!r}")
            try:
                gold_indices = [candidate_index[word] for word in gold]
            except KeyError as error:
                raise ValueError(
                    f"gold translation is not in the candidate vocabulary: {error.args[0]!r}"
                ) from error

            best_gold = min(gold_indices, key=lambda i: (-scores[i], i))
            best_score = scores[best_gold]
            best_gold_rank = 1 + int(np.count_nonzero(scores > best_score))
            best_gold_rank += int(np.count_nonzero(scores[:best_gold] == best_score))

            top_indices = top_candidate_indices(scores, top_count)
            predicted = tuple(candidate_words[index] for index in top_indices)
            predictions.append(
                RetrievalPrediction(source, gold, predicted, best_gold_rank)
            )

    query_count = len(predictions)
    return RetrievalEvaluation(
        precision_at_1=sum(item.best_gold_rank <= 1 for item in predictions)
        / query_count,
        precision_at_5=sum(item.best_gold_rank <= 5 for item in predictions)
        / query_count,
        mean_reciprocal_rank=sum(1.0 / item.best_gold_rank for item in predictions)
        / query_count,
        predictions=tuple(predictions),
    )
