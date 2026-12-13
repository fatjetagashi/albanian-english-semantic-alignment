"""Paired percentile bootstrap intervals for query-level retrieval gains."""

import numpy as np

from .evaluation import RetrievalEvaluation


def paired_gain_intervals(
    baseline: RetrievalEvaluation,
    model: RetrievalEvaluation,
    *,
    seed: int = 42,
    draws: int = 10000,
) -> dict:
    """Resample source queries jointly, conditional on the two fitted models."""
    if draws < 1 or not baseline.predictions:
        raise ValueError("positive draw and query counts are required")
    ranks = []
    for left, right in zip(baseline.predictions, model.predictions, strict=True):
        if left.source != right.source or left.gold != right.gold:
            raise ValueError("paired evaluations must use the same queries and gold")
        ranks.append((left.best_gold_rank, right.best_gold_rank))
    rank = np.array(ranks)
    scores = np.stack((rank == 1, rank <= 5, 1 / rank), axis=-1)
    differences = scores[:, 1] - scores[:, 0]
    rng = np.random.default_rng(seed)
    means = np.empty((draws, 3))
    for start in range(0, draws, 64):
        block = means[start:start + 64]
        indices = rng.integers(len(rank), size=(len(block), len(rank)))
        block[:] = differences[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975], axis=0)
    metrics = {}
    names = ("precision_at_1", "precision_at_5", "mean_reciprocal_rank")
    for index, name in enumerate(names):
        metrics[name] = {
            "gain": float(differences[:, index].mean()),
            "lower": float(lower[index]),
            "upper": float(upper[index]),
        }
    return {
        "unit": "Albanian query",
        "draws": draws,
        "seed": seed,
        "level": 0.95,
        "contrast": "RCSLS+CSLS minus Procrustes+CSLS",
        "metrics": metrics,
    }
