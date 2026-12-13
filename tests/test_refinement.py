import numpy as np
import pytest

from src.refinement import build_mutual_csls_dictionary


def test_builds_mutual_csls_pairs_from_identical_spaces() -> None:
    pairs = build_mutual_csls_dictionary(
        ("sq-one", "sq-two", "sq-three"),
        np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
        ("en-one", "en-two", "en-three"),
        np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
        neighbors=1,
        batch_size=2,
    )

    assert [(pair.source, pair.target) for pair in pairs] == [
        ("sq-one", "en-one"),
        ("sq-two", "en-two"),
        ("sq-three", "en-three"),
    ]


def test_keeps_only_mutual_nearest_csls_pairs() -> None:
    pairs = build_mutual_csls_dictionary(
        ("sq-first", "sq-second"),
        np.array([[1.0, 0.0], [0.99, 0.1]]),
        ("en-one",),
        np.array([[1.0, 0.0]]),
        neighbors=1,
        batch_size=1,
    )

    assert [(pair.source, pair.target) for pair in pairs] == [("sq-first", "en-one")]


def test_rejects_duplicate_pseudo_dictionary_words() -> None:
    with pytest.raises(ValueError, match="source words must be unique"):
        build_mutual_csls_dictionary(
            ("same", "same"),
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            ("en-one", "en-two"),
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            neighbors=1,
        )
