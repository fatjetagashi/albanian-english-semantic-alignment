"""Compare alignment quality with different training dictionary sizes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.alignment import align_vectors, learn_orthogonal_mapping
from src.dictionary_loader import (
    filter_dictionary,
    load_muse_dictionary,
    validate_disjoint_splits,
)
from src.embedding_loader import load_fasttext_vectors
from src.evaluation import evaluate_translation_retrieval
from src.experiments import nested_training_subsets
from src.preprocessing import build_training_matrices, group_gold_translations

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "generated",
    )
    parser.add_argument("--vocab-size", type=int, default=100_000)
    parser.add_argument(
        "--train-sizes", type=int, nargs="+", default=[1_000, 3_000, 5_000]
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.sq.{args.vocab_size}.vec"
    )
    target_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.en.{args.vocab_size}.vec"
    )
    if source_embeddings.dimension != target_embeddings.dimension:
        raise ValueError("Albanian and English embedding dimensions do not match")

    train_pairs = load_muse_dictionary(args.data_dir / "sq-en.0-5000.txt")
    test_pairs = load_muse_dictionary(args.data_dir / "sq-en.5000-6500.txt")
    validate_disjoint_splits(train_pairs, test_pairs)

    train = filter_dictionary(
        train_pairs,
        source_embeddings.word_to_index,
        target_embeddings.word_to_index,
    )
    test = filter_dictionary(
        test_pairs,
        source_embeddings.word_to_index,
        target_embeddings.word_to_index,
    )

    requested_sizes = list(args.train_sizes)
    if train.retained_pairs not in requested_sizes:
        requested_sizes.append(train.retained_pairs)
    subsets = nested_training_subsets(train.pairs, requested_sizes, seed=args.seed)

    gold_translations = group_gold_translations(test.pairs)
    query_words = tuple(gold_translations)
    query_vectors = np.stack([source_embeddings.vector(word) for word in query_words])
    results = []

    for training_size, training_pairs in subsets.items():
        source_train, target_train = build_training_matrices(
            training_pairs,
            source_embeddings,
            target_embeddings,
        )
        mapping = learn_orthogonal_mapping(source_train, target_train)
        aligned_queries = align_vectors(query_vectors, mapping)
        evaluation = evaluate_translation_retrieval(
            query_words,
            aligned_queries,
            target_embeddings.words,
            target_embeddings.vectors,
            gold_translations,
            batch_size=args.batch_size,
        )
        result = {
            "training_pairs": training_size,
            "precision_at_1": evaluation.precision_at_1,
            "precision_at_5": evaluation.precision_at_5,
            "mean_reciprocal_rank": evaluation.mean_reciprocal_rank,
        }
        results.append(result)
        print(
            f"train={training_size:,}: "
            f"P@1={evaluation.precision_at_1:.4f}, "
            f"P@5={evaluation.precision_at_5:.4f}, "
            f"MRR={evaluation.mean_reciprocal_rank:.4f}",
            flush=True,
        )

    summary = {
        "method": "supervised orthogonal Procrustes with cosine retrieval",
        "sampling": "nested random subsets",
        "random_seed": args.seed,
        "vocabulary_rows_requested": args.vocab_size,
        "test_queries": len(query_words),
        "english_candidates": len(target_embeddings),
        "results": results,
    }
    (args.output_dir / "training_size_comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "training_size_comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"saved comparison: {args.output_dir}")


if __name__ == "__main__":
    main()
