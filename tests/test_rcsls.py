import numpy as np

from src.alignment import normalize_rows
from src.rcsls import _rcsls_loss_and_gradient, fit_rcsls


def test_rcsls_gradient_matches_finite_difference() -> None:
    generator = np.random.default_rng(23)
    source_pairs = normalize_rows(generator.normal(size=(5, 4)).astype(np.float32))
    target_pairs = normalize_rows(generator.normal(size=(5, 4)).astype(np.float32))
    source_candidates = normalize_rows(
        generator.normal(size=(12, 4)).astype(np.float32)
    )
    target_candidates = normalize_rows(
        generator.normal(size=(13, 4)).astype(np.float32)
    )
    mapping = np.eye(4, dtype=np.float32) + generator.normal(
        scale=0.03,
        size=(4, 4),
    ).astype(np.float32)

    _, gradient = _rcsls_loss_and_gradient(
        source_pairs,
        target_pairs,
        source_candidates,
        target_candidates,
        mapping,
        neighbors=2,
        batch_size=3,
    )

    step = 1e-3
    plus = mapping.copy()
    minus = mapping.copy()
    plus[1, 2] += step
    minus[1, 2] -= step
    loss_plus = _rcsls_loss_and_gradient(
        source_pairs,
        target_pairs,
        source_candidates,
        target_candidates,
        plus,
        neighbors=2,
        batch_size=3,
    )[0]
    loss_minus = _rcsls_loss_and_gradient(
        source_pairs,
        target_pairs,
        source_candidates,
        target_candidates,
        minus,
        neighbors=2,
        batch_size=3,
    )[0]

    finite_difference = (loss_plus - loss_minus) / (2 * step)
    assert np.isclose(gradient[1, 2], finite_difference, atol=2e-3)


def test_fit_rcsls_returns_requested_checkpoints() -> None:
    generator = np.random.default_rng(42)
    source_pairs = normalize_rows(generator.normal(size=(8, 5)).astype(np.float32))
    target_pairs = normalize_rows(generator.normal(size=(8, 5)).astype(np.float32))
    source_candidates = normalize_rows(
        generator.normal(size=(16, 5)).astype(np.float32)
    )
    target_candidates = normalize_rows(
        generator.normal(size=(17, 5)).astype(np.float32)
    )

    result = fit_rcsls(
        source_pairs,
        target_pairs,
        source_candidates,
        target_candidates,
        neighbors=3,
        learning_rate=0.1,
        iterations=3,
        batch_size=4,
        checkpoint_iterations=(1, 3),
    )

    assert result.accepted_iterations == 3
    assert set(result.checkpoint_mappings) == {1, 3}
    assert np.all(np.isfinite(result.mapping))
    assert all(np.isfinite(loss) for loss in result.loss_history)


def test_fit_rcsls_rejects_invalid_neighborhood_size() -> None:
    vectors = np.eye(4, dtype=np.float32)

    try:
        fit_rcsls(vectors, vectors, vectors, vectors, neighbors=5)
    except ValueError as error:
        assert "neighbors" in str(error)
    else:
        raise AssertionError("expected a ValueError for too many neighbors")
