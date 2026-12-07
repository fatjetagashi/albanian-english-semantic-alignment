"""Validate downloaded resources and report vocabulary coverage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.dictionary_loader import (
    dictionary_overlap,
    filter_dictionary,
    load_muse_dictionary,
)
from src.embedding_loader import load_fasttext_vectors


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--vocab-size", type=int, default=50_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "data_summary.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sq_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.sq.{args.vocab_size}.vec"
    )
    en_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.en.{args.vocab_size}.vec"
    )
    if sq_embeddings.dimension != en_embeddings.dimension:
        raise ValueError("Albanian and English embedding dimensions do not match")

    train_pairs = load_muse_dictionary(args.data_dir / "sq-en.0-5000.txt")
    test_pairs = load_muse_dictionary(args.data_dir / "sq-en.5000-6500.txt")
    overlap = dictionary_overlap(train_pairs, test_pairs)
    if overlap:
        raise ValueError(f"train/test leakage detected: {len(overlap)} exact pairs")

    train = filter_dictionary(
        train_pairs,
        sq_embeddings.word_to_index,
        en_embeddings.word_to_index,
    )
    test = filter_dictionary(
        test_pairs,
        sq_embeddings.word_to_index,
        en_embeddings.word_to_index,
    )
    summary = {
        "embedding_dimension": sq_embeddings.dimension,
        "albanian_vocabulary": len(sq_embeddings),
        "english_vocabulary": len(en_embeddings),
        "train": {
            "total": train.total_pairs,
            "retained": train.retained_pairs,
            "coverage": train.coverage,
            "missing_source": train.missing_source,
            "missing_target": train.missing_target,
            "missing_both": train.missing_both,
        },
        "test": {
            "total": test.total_pairs,
            "retained": test.retained_pairs,
            "coverage": test.coverage,
            "missing_source": test.missing_source,
            "missing_target": test.missing_target,
            "missing_both": test.missing_both,
        },
        "exact_train_test_overlap": len(overlap),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved summary: {args.output}")


if __name__ == "__main__":
    main()
