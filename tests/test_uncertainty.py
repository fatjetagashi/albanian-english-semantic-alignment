import numpy as np
import pytest

from src.evaluation import evaluate_translation_retrieval
from src.uncertainty import paired_gain_intervals


def test_paired_intervals_follow_query_differences():
    words = ("a", "b")
    matrix = np.eye(2)
    gold = {"a": ("a",), "b": ("b",)}
    good = evaluate_translation_retrieval(words, matrix, words, matrix, gold)
    bad = evaluate_translation_retrieval(words, matrix[::-1], words, matrix, gold)
    metrics = paired_gain_intervals(bad, good, draws=32)["metrics"]
    assert metrics["precision_at_1"] == dict(gain=1, lower=1, upper=1)
    assert metrics["mean_reciprocal_rank"]["gain"] == 0.5
    reordered = evaluate_translation_retrieval(words[::-1], matrix[::-1], words, matrix, gold)
    with pytest.raises(ValueError, match="same queries"):
        paired_gain_intervals(reordered, good)
