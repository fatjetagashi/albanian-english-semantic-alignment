"""Load and validate MUSE Albanian-English bilingual dictionaries."""

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from .text import normalize_token


@dataclass(frozen=True, slots=True, order=True)
class BilingualPair:
    source: str
    target: str


@dataclass(frozen=True, slots=True)
class FilteredDictionary:
    """Vocabulary-filtered pairs with mutually exclusive OOV statistics."""

    pairs: tuple[BilingualPair, ...]
    total_pairs: int
    missing_source: int
    missing_target: int
    missing_both: int

    @property
    def retained_pairs(self) -> int:
        return len(self.pairs)

    @property
    def coverage(self) -> float:
        return self.retained_pairs / self.total_pairs if self.total_pairs else 0.0


def load_muse_dictionary(
    path: str | Path,
    *,
    max_pairs: int | None = None,
) -> list[BilingualPair]:
    """Load a two-column, whitespace-separated MUSE dictionary."""
    dictionary_path = Path(path)
    if max_pairs is not None and max_pairs < 1:
        raise ValueError("max_pairs must be a positive integer")

    pairs: list[BilingualPair] = []
    seen: set[BilingualPair] = set()
    with dictionary_path.open(encoding="utf-8") as dictionary_file:
        for line_number, line in enumerate(dictionary_file, start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 2:
                raise ValueError(
                    f"expected two columns at {dictionary_path}:{line_number}"
                )

            pair = BilingualPair(
                source=normalize_token(fields[0]),
                target=normalize_token(fields[1]),
            )
            if not pair.source or not pair.target or pair in seen:
                continue

            seen.add(pair)
            pairs.append(pair)
            if max_pairs is not None and len(pairs) >= max_pairs:
                break

    if not pairs:
        raise ValueError(f"no bilingual pairs were loaded from {dictionary_path}")
    return pairs


def filter_dictionary(
    pairs: Collection[BilingualPair],
    source_vocabulary: Collection[str],
    target_vocabulary: Collection[str],
) -> FilteredDictionary:
    """Keep in-vocabulary pairs and report why other pairs were removed."""
    source_words = set(source_vocabulary)
    target_words = set(target_vocabulary)
    retained: list[BilingualPair] = []
    missing_source = 0
    missing_target = 0
    missing_both = 0

    for pair in pairs:
        source_present = pair.source in source_words
        target_present = pair.target in target_words
        if source_present and target_present:
            retained.append(pair)
        elif not source_present and not target_present:
            missing_both += 1
        elif not source_present:
            missing_source += 1
        else:
            missing_target += 1

    return FilteredDictionary(
        pairs=tuple(retained),
        total_pairs=len(pairs),
        missing_source=missing_source,
        missing_target=missing_target,
        missing_both=missing_both,
    )


def dictionary_overlap(
    train_pairs: Collection[BilingualPair],
    test_pairs: Collection[BilingualPair],
) -> set[BilingualPair]:
    """Return exact bilingual pairs shared by train and test splits."""
    return set(train_pairs).intersection(test_pairs)


def validate_disjoint_splits(
    train_pairs: Collection[BilingualPair],
    test_pairs: Collection[BilingualPair],
) -> None:
    """Reject exact-pair or source-word overlap between train and test data."""
    pair_overlap = dictionary_overlap(train_pairs, test_pairs)
    if pair_overlap:
        raise ValueError(f"exact train/test pair overlap detected: {len(pair_overlap)}")

    train_sources = {pair.source for pair in train_pairs}
    test_sources = {pair.source for pair in test_pairs}
    source_overlap = train_sources.intersection(test_sources)
    if source_overlap:
        raise ValueError(f"train/test source overlap detected: {len(source_overlap)}")
