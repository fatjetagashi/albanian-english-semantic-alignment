"""Select cosine or CSLS retrieval on train-only validation, then test once."""

from __future__ import annotations

import argparse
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
from src.evaluation import RetrievalEvaluation, evaluate_translation_retrieval
from src.experiments import split_pairs_by_source
from src.preprocessing import build_training_matrices, group_gold_translations

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "generated"
        / "retrieval_method_comparison.json",
    )
    parser.add_argument("--vocab-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csls-neighbors", type=int, default=10)
    parser.add_argument("--csls-reference-size", type=int, default=10_000)
    return parser.parse_args()


def metric_summary(evaluation: RetrievalEvaluation) -> dict[str, float | int]:
    return {
        "queries": evaluation.query_count,
        "precision_at_1": evaluation.precision_at_1,
        "precision_at_5": evaluation.precision_at_5,
        "mean_reciprocal_rank": evaluation.mean_reciprocal_rank,
    }


def evaluate_method(
    *,
    scoring: str,
    query_words: tuple[str, ...],
    query_vectors: np.ndarray,
    candidate_words: tuple[str, ...],
    candidate_vectors: np.ndarray,
    gold_translations: dict[str, tuple[str, ...]],
    source_reference_vectors: np.ndarray,
    batch_size: int,
    csls_neighbors: int,
) -> RetrievalEvaluation:
    return evaluate_translation_retrieval(
        query_words,
        query_vectors,
        candidate_words,
        candidate_vectors,
        gold_translations,
        batch_size=batch_size,
        scoring=scoring,
        source_reference_vectors=(
            source_reference_vectors if scoring == "csls" else None
        ),
        csls_neighbors=csls_neighbors,
    )


def main() -> None:
    args = parse_args()
    if args.csls_neighbors < 1:
        raise ValueError("csls-neighbors must be positive")
    if args.csls_reference_size < args.csls_neighbors:
        raise ValueError("CSLS reference size must be at least csls-neighbors")

    source_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.sq.{args.vocab_size}.vec"
    )
    target_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.en.{args.vocab_size}.vec"
    )
    if source_embeddings.dimension != target_embeddings.dimension:
        raise ValueError("Albanian and English embedding dimensions do not match")

    train_raw = load_muse_dictionary(args.data_dir / "sq-en.0-5000.txt")
    test_raw = load_muse_dictionary(args.data_dir / "sq-en.5000-6500.txt")
    validate_disjoint_splits(train_raw, test_raw)
    train = filter_dictionary(
        train_raw,
        source_embeddings.word_to_index,
        target_embeddings.word_to_index,
    )
    test = filter_dictionary(
        test_raw,
        source_embeddings.word_to_index,
        target_embeddings.word_to_index,
    )
    train_pairs, validation_pairs = split_pairs_by_source(
        train.pairs,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    validate_disjoint_splits(train_pairs, validation_pairs)

    reference_size = min(args.csls_reference_size, len(source_embeddings))
    source_reference_vectors = source_embeddings.vectors[:reference_size]
    candidate_words = target_embeddings.words
    candidate_vectors = target_embeddings.vectors

    validation_source, validation_target = build_training_matrices(
        train_pairs,
        source_embeddings,
        target_embeddings,
    )
    validation_mapping = learn_orthogonal_mapping(
        validation_source,
        validation_target,
    )
    validation_gold = group_gold_translations(validation_pairs)
    validation_words = tuple(validation_gold)
    validation_vectors = np.stack(
        [source_embeddings.vector(word) for word in validation_words]
    )
    aligned_validation = align_vectors(validation_vectors, validation_mapping)
    aligned_validation_references = align_vectors(
        source_reference_vectors,
        validation_mapping,
    )

    validation_results = {}
    for scoring in ("cosine", "csls"):
        result = evaluate_method(
            scoring=scoring,
            query_words=validation_words,
            query_vectors=aligned_validation,
            candidate_words=candidate_words,
            candidate_vectors=candidate_vectors,
            gold_translations=validation_gold,
            source_reference_vectors=aligned_validation_references,
            batch_size=args.batch_size,
            csls_neighbors=args.csls_neighbors,
        )
        validation_results[scoring] = metric_summary(result)
        print(
            f"validation {scoring}: "
            f"P@1={result.precision_at_1:.4f}, "
            f"P@5={result.precision_at_5:.4f}, "
            f"MRR={result.mean_reciprocal_rank:.4f}",
            flush=True,
        )

    selected_method = (
        "csls"
        if validation_results["csls"]["mean_reciprocal_rank"]
        > validation_results["cosine"]["mean_reciprocal_rank"]
        else "cosine"
    )
    print(f"selected on validation MRR: {selected_method}", flush=True)

    full_source, full_target = build_training_matrices(
        train.pairs,
        source_embeddings,
        target_embeddings,
    )
    full_mapping = learn_orthogonal_mapping(full_source, full_target)
    test_gold = group_gold_translations(test.pairs)
    test_words = tuple(test_gold)
    test_vectors = np.stack([source_embeddings.vector(word) for word in test_words])
    aligned_test = align_vectors(test_vectors, full_mapping)
    aligned_test_references = align_vectors(
        source_reference_vectors,
        full_mapping,
    )
    final_test_results = {}
    for scoring in ("cosine", "csls"):
        result = evaluate_method(
            scoring=scoring,
            query_words=test_words,
            query_vectors=aligned_test,
            candidate_words=candidate_words,
            candidate_vectors=candidate_vectors,
            gold_translations=test_gold,
            source_reference_vectors=aligned_test_references,
            batch_size=args.batch_size,
            csls_neighbors=args.csls_neighbors,
        )
        final_test_results[scoring] = metric_summary(result)
        print(
            f"final test {scoring}: "
            f"P@1={result.precision_at_1:.4f}, "
            f"P@5={result.precision_at_5:.4f}, "
            f"MRR={result.mean_reciprocal_rank:.4f}",
            flush=True,
        )

    summary = {
        "method": "supervised orthogonal Procrustes",
        "retrieval_selection_metric": "validation mean reciprocal rank",
        "random_seed": args.seed,
        "validation_fraction_by_source": args.validation_fraction,
        "validation_training_pairs": len(train_pairs),
        "validation_queries": len(validation_words),
        "full_training_pairs": train.retained_pairs,
        "final_test_queries": len(test_words),
        "english_candidates": len(candidate_words),
        "csls_neighbors": args.csls_neighbors,
        "csls_source_reference_vocabulary": reference_size,
        "csls_source_reference_sampling": "first frequency-ordered Albanian vocabulary entries",
        "validation": validation_results,
        "selected_method": selected_method,
        "final_test": {
            "metrics_reported_for_both_predefined_methods": final_test_results,
            "method_selected_before_final_test": selected_method,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"saved comparison: {args.output}")


if __name__ == "__main__":
    main()
