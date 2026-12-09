import pytest

from src.dictionary_loader import BilingualPair
from src.experiments import nested_training_subsets

PAIRS = tuple(
    BilingualPair(f"sq-{index}", f"en-{index}") for index in range(10)
)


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
