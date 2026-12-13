import numpy as np
import pytest

from src.evaluation import (
    compute_csls_candidate_density,
    evaluate_translation_retrieval,
)


def test_tied_scores_use_candidate_order_for_display_and_metrics() -> None:
    words = tuple("abcdefg")
    result = evaluate_translation_retrieval(
        ["x"], np.ones((1, 2)), words, np.ones((7, 2)), {"x": ["g", "f"]}
    )
    assert result.predictions[0].predicted == words[:5]
    assert result.predictions[0].best_gold_rank == 6
    assert result.precision_at_5 == 0
    assert result.mean_reciprocal_rank == pytest.approx(1 / 6)


def test_retrieval_metrics_use_the_best_valid_translation_rank() -> None:
    evaluation = evaluate_translation_retrieval(
        query_words=("shtëpi", "libër"),
        aligned_query_vectors=np.array([[1.0, 0.0], [0.0, 1.0]]),
        candidate_words=("building", "house", "book"),
        candidate_vectors=np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
        gold_translations={"shtëpi": ("house",), "libër": ("book",)},
        batch_size=1,
    )

    assert evaluation.query_count == 2
    assert evaluation.precision_at_1 == pytest.approx(0.5)
    assert evaluation.precision_at_5 == pytest.approx(1.0)
    assert evaluation.mean_reciprocal_rank == pytest.approx(0.75)
    assert evaluation.predictions[0].best_gold_rank == 2


def test_retrieval_accepts_multiple_gold_translations() -> None:
    evaluation = evaluate_translation_retrieval(
        query_words=("bankë",),
        aligned_query_vectors=np.array([[1.0, 0.0]]),
        candidate_words=("bench", "bank"),
        candidate_vectors=np.array([[1.0, 0.0], [0.0, 1.0]]),
        gold_translations={"bankë": ("bank", "bench")},
    )

    assert evaluation.precision_at_1 == pytest.approx(1.0)


def test_retrieval_rejects_gold_outside_candidate_vocabulary() -> None:
    with pytest.raises(ValueError, match="not in the candidate vocabulary"):
        evaluate_translation_retrieval(
            query_words=("shtëpi",),
            aligned_query_vectors=np.array([[1.0, 0.0]]),
            candidate_words=("book",),
            candidate_vectors=np.array([[0.0, 1.0]]),
            gold_translations={"shtëpi": ("house",)},
        )


def test_csls_candidate_density_matches_top_neighbor_means() -> None:
    density = compute_csls_candidate_density(
        np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]]),
        np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
        neighbors=2,
        batch_size=1,
    )

    np.testing.assert_allclose(density, [0.9, 0.8, -0.4], atol=1e-6)


def test_csls_retrieval_uses_source_and_target_neighborhoods() -> None:
    evaluation = evaluate_translation_retrieval(
        query_words=("shtëpi",),
        aligned_query_vectors=np.array([[1.0, 0.0]]),
        candidate_words=("house", "building", "river"),
        candidate_vectors=np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
        gold_translations={"shtëpi": ("house",)},
        scoring="csls",
        source_reference_vectors=np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
        csls_neighbors=2,
    )

    assert evaluation.query_count == 1
    assert evaluation.predictions[0].predicted[0] == "house"
    assert evaluation.precision_at_1 == pytest.approx(1.0)


def test_csls_requires_source_reference_vectors() -> None:
    with pytest.raises(ValueError, match="requires source_reference_vectors"):
        evaluate_translation_retrieval(
            query_words=("shtëpi",),
            aligned_query_vectors=np.array([[1.0, 0.0]]),
            candidate_words=("house",),
            candidate_vectors=np.array([[1.0, 0.0]]),
            gold_translations={"shtëpi": ("house",)},
            scoring="csls",
        )
