import pytest

from src.dictionary_loader import BilingualPair
from src.experiments import nested_training_subsets, split_pairs_by_source

PAIRS = tuple(BilingualPair(f"sq-{index}", f"en-{index}") for index in range(10))


def test_training_subsets_are_reproducible_and_nested() -> None:
    first = nested_training_subsets(PAIRS, (3, 7, 10), seed=42)
    second = nested_training_subsets(PAIRS, (3, 7, 10), seed=42)

    assert first == second
    assert len(first[3]) == 3
    assert len(first[7]) == 7
    assert set(first[3]).issubset(first[7])
    assert first[10] == PAIRS


@pytest.mark.parametrize("sizes", [(), (0,), (11,), (3, 3)])
def test_training_subsets_reject_invalid_sizes(sizes: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        nested_training_subsets(PAIRS, sizes)


def test_validation_split_is_reproducible_and_source_disjoint() -> None:
    pairs = PAIRS + (BilingualPair("sq-0", "en-alternate"),)

    first_train, first_validation = split_pairs_by_source(
        pairs,
        validation_fraction=0.3,
        seed=42,
    )
    second_train, second_validation = split_pairs_by_source(
        pairs,
        validation_fraction=0.3,
        seed=42,
    )

    assert (first_train, first_validation) == (second_train, second_validation)
    assert {pair.source for pair in first_train}.isdisjoint(
        pair.source for pair in first_validation
    )
    assert len(first_train) + len(first_validation) == len(pairs)
    assert all(pair in first_train or pair in first_validation for pair in pairs)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.1])
def test_validation_split_rejects_invalid_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="validation_fraction"):
        split_pairs_by_source(PAIRS, validation_fraction=fraction)
