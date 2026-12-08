"""Prepare normalized training matrices and grouped test translations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.dictionary_loader import (
    BilingualPair,
    dictionary_overlap,
    filter_dictionary,
    load_muse_dictionary,
)
from src.embedding_loader import load_fasttext_vectors
from src.preprocessing import build_training_matrices, group_gold_translations


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
    )
    parser.add_argument("--vocab-size", type=int, default=100_000)
    return parser.parse_args()


def save_pairs(path: Path, pairs: tuple[BilingualPair, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["albanian", "english"])
        writer.writerows((pair.source, pair.target) for pair in pairs)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sq_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.sq.{args.vocab_size}.vec"
    )
    en_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.en.{args.vocab_size}.vec"
    )
    if sq_embeddings.dimension != en_embeddings.dimension:
        raise ValueError("Albanian and English embedding dimensions do not match")

    original_train = load_muse_dictionary(args.data_dir / "sq-en.0-5000.txt")
    original_test = load_muse_dictionary(args.data_dir / "sq-en.5000-6500.txt")
    if dictionary_overlap(original_train, original_test):
        raise ValueError("exact train/test pair overlap detected")

    train_sources = {pair.source for pair in original_train}
    test_sources = {pair.source for pair in original_test}
    source_overlap = train_sources.intersection(test_sources)
    if source_overlap:
        raise ValueError(f"train/test source overlap detected: {len(source_overlap)}")

    train = filter_dictionary(
        original_train,
        sq_embeddings.word_to_index,
        en_embeddings.word_to_index,
    )
    test = filter_dictionary(
        original_test,
        sq_embeddings.word_to_index,
        en_embeddings.word_to_index,
    )
    source_matrix, target_matrix = build_training_matrices(
        train.pairs,
        sq_embeddings,
        en_embeddings,
    )
    test_gold = group_gold_translations(test.pairs)

    np.savez(
        args.output_dir / "training_matrices.npz",
        source=source_matrix,
        target=target_matrix,
    )
    save_pairs(args.output_dir / "train_pairs.csv", train.pairs)
    (args.output_dir / "test_gold.json").write_text(
        json.dumps(test_gold, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "vocabulary_rows_requested": args.vocab_size,
        "embedding_dimension": sq_embeddings.dimension,
        "albanian_vocabulary": len(sq_embeddings),
        "english_vocabulary": len(en_embeddings),
        "train": {
            "original_pairs": len(original_train),
            "retained_pairs": train.retained_pairs,
            "pair_coverage": train.coverage,
            "original_queries": len(train_sources),
            "retained_queries": len({pair.source for pair in train.pairs}),
        },
        "test": {
            "original_pairs": len(original_test),
            "retained_pairs": test.retained_pairs,
            "pair_coverage": test.coverage,
            "original_queries": len(test_sources),
            "retained_queries": len(test_gold),
        },
        "training_matrix_shape": list(source_matrix.shape),
        "exact_pair_overlap": 0,
        "source_query_overlap": 0,
    }
    (args.output_dir / "preprocessing_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved processed data: {args.output_dir}")


if __name__ == "__main__":
    main()
