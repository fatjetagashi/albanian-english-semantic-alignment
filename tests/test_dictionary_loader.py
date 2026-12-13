from pathlib import Path

import pytest

from src.dictionary_loader import (
    BilingualPair,
    dictionary_overlap,
    filter_dictionary,
    load_muse_dictionary,
    validate_disjoint_splits,
)


def test_loads_normalizes_and_deduplicates_pairs(tmp_path: Path) -> None:
    path = tmp_path / "dictionary.txt"
    path.write_text("SHTËPI HOUSE\nlibër book\nshtëpi house\n", encoding="utf-8")

    pairs = load_muse_dictionary(path)

    assert pairs == [
        BilingualPair("shtëpi", "house"),
        BilingualPair("libër", "book"),
    ]


def test_reports_mutually_exclusive_oov_counts() -> None:
    pairs = [
        BilingualPair("shtëpi", "house"),
        BilingualPair("mungon", "book"),
        BilingualPair("libër", "missing"),
        BilingualPair("asnjë", "neither"),
    ]

    result = filter_dictionary(
        pairs,
        source_vocabulary={"shtëpi", "libër"},
        target_vocabulary={"house", "book"},
    )

    assert result.pairs == (BilingualPair("shtëpi", "house"),)
    assert result.total_pairs == 4
    assert result.missing_source == 1
    assert result.missing_target == 1
    assert result.missing_both == 1
    assert result.coverage == pytest.approx(0.25)


def test_detects_exact_train_test_overlap() -> None:
    shared = BilingualPair("shtëpi", "house")

    overlap = dictionary_overlap(
        [shared, BilingualPair("libër", "book")],
        [shared, BilingualPair("qytet", "city")],
    )

    assert overlap == {shared}


def test_validates_disjoint_train_and_test_sources() -> None:
    train = [BilingualPair("shtëpi", "house")]
    test = [BilingualPair("shtëpi", "home")]

    with pytest.raises(ValueError, match="source overlap"):
        validate_disjoint_splits(train, test)


def test_validates_disjoint_train_and_test_pairs() -> None:
    shared = BilingualPair("shtëpi", "house")

    with pytest.raises(ValueError, match="exact train/test pair overlap"):
        validate_disjoint_splits([shared], [shared])


def test_rejects_dictionary_rows_with_more_than_two_columns(tmp_path: Path) -> None:
    path = tmp_path / "invalid.txt"
    path.write_text("new york qytet\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected two columns"):
        load_muse_dictionary(path)
