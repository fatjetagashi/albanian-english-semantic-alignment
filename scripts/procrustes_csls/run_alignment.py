"""Train the real Albanian-English mapping and evaluate word retrieval."""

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
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=PROJECT_ROOT / "models",
    )
    parser.add_argument("--vocab-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--retrieval-metric",
        choices=("cosine", "csls"),
        default="cosine",
        help="similarity score used to rank English candidates",
    )
    parser.add_argument("--csls-neighbors", type=int, default=10)
    parser.add_argument("--csls-reference-size", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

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

    source_train, target_train = build_training_matrices(
        train.pairs,
        source_embeddings,
        target_embeddings,
    )
    mapping = learn_orthogonal_mapping(source_train, target_train)

    gold_translations = group_gold_translations(test.pairs)
    query_words = tuple(gold_translations)
    query_vectors = np.stack([source_embeddings.vector(word) for word in query_words])
    aligned_queries = align_vectors(query_vectors, mapping)
    source_reference_vectors = None
    if args.retrieval_metric == "csls":
        if args.csls_reference_size < args.csls_neighbors:
            raise ValueError("CSLS reference size must be at least csls-neighbors")
        reference_size = min(args.csls_reference_size, len(source_embeddings))
        source_reference_vectors = align_vectors(
            source_embeddings.vectors[:reference_size],
            mapping,
        )

    evaluation = evaluate_translation_retrieval(
        query_words,
        aligned_queries,
        target_embeddings.words,
        target_embeddings.vectors,
        gold_translations,
        batch_size=args.batch_size,
        scoring=args.retrieval_metric,
        source_reference_vectors=source_reference_vectors,
        csls_neighbors=args.csls_neighbors,
    )

    np.save(args.model_dir / "orthogonal_mapping.npy", mapping)
    summary = {
        "method": (
            "supervised orthogonal Procrustes with "
            f"{args.retrieval_metric.upper()} retrieval"
        ),
        "retrieval_metric": args.retrieval_metric,
        "vocabulary_rows_requested": args.vocab_size,
        "embedding_dimension": source_embeddings.dimension,
        "training_pairs": train.retained_pairs,
        "test_queries": evaluation.query_count,
        "english_candidates": len(target_embeddings),
        "precision_at_1": evaluation.precision_at_1,
        "precision_at_5": evaluation.precision_at_5,
        "mean_reciprocal_rank": evaluation.mean_reciprocal_rank,
    }
    if args.retrieval_metric == "csls":
        summary["csls_neighbors"] = args.csls_neighbors
        summary["csls_reference_vocabulary"] = min(
            args.csls_reference_size,
            len(source_embeddings),
        )
        summary["csls_source_reference_sampling"] = (
            "first frequency-ordered Albanian vocabulary entries"
        )
    (args.output_dir / "alignment_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    with (args.output_dir / "alignment_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.writer(output)
        writer.writerow(["albanian", "gold_english", "top_5", "best_gold_rank"])
        for prediction in evaluation.predictions:
            writer.writerow(
                [
                    prediction.source,
                    " | ".join(prediction.gold),
                    " | ".join(prediction.predicted),
                    prediction.best_gold_rank,
                ]
            )

    print(json.dumps(summary, indent=2))
    print(f"saved model: {args.model_dir / 'orthogonal_mapping.npy'}")
    print(f"saved results: {args.output_dir}")


if __name__ == "__main__":
    main()
