"""Evaluate supervised Procrustes self-learning on train-only validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.alignment import align_vectors, learn_orthogonal_mapping
from src.dictionary_loader import (
    BilingualPair,
    filter_dictionary,
    load_muse_dictionary,
    validate_disjoint_splits,
)
from src.embedding_loader import EmbeddingTable, load_fasttext_vectors
from src.evaluation import RetrievalEvaluation, evaluate_translation_retrieval
from src.experiments import split_pairs_by_source
from src.preprocessing import build_training_matrices, group_gold_translations
from src.refinement import build_mutual_csls_dictionary

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "generated" / "refinement_comparison.json",
    )
    parser.add_argument("--vocab-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--csls-neighbors", type=int, default=10)
    parser.add_argument("--csls-reference-size", type=int, default=10_000)
    parser.add_argument("--pseudo-source-size", type=int, default=15_000)
    parser.add_argument("--pseudo-target-size", type=int, default=20_000)
    return parser.parse_args()


def fit_mapping(
    pairs: tuple[BilingualPair, ...],
    source_embeddings: EmbeddingTable,
    target_embeddings: EmbeddingTable,
) -> np.ndarray:
    source, target = build_training_matrices(
        pairs,
        source_embeddings,
        target_embeddings,
    )
    return learn_orthogonal_mapping(source, target)


def evaluate_csls(
    *,
    mapping: np.ndarray,
    query_gold: dict[str, tuple[str, ...]],
    source_embeddings: EmbeddingTable,
    target_embeddings: EmbeddingTable,
    source_reference_vectors: np.ndarray,
    batch_size: int,
    csls_neighbors: int,
) -> RetrievalEvaluation:
    query_words = tuple(query_gold)
    query_vectors = np.stack([source_embeddings.vector(word) for word in query_words])
    return evaluate_translation_retrieval(
        query_words,
        align_vectors(query_vectors, mapping),
        target_embeddings.words,
        target_embeddings.vectors,
        query_gold,
        batch_size=batch_size,
        scoring="csls",
        source_reference_vectors=align_vectors(source_reference_vectors, mapping),
        csls_neighbors=csls_neighbors,
    )


def metric_summary(evaluation: RetrievalEvaluation) -> dict[str, float | int]:
    return {
        "queries": evaluation.query_count,
        "precision_at_1": evaluation.precision_at_1,
        "precision_at_5": evaluation.precision_at_5,
        "mean_reciprocal_rank": evaluation.mean_reciprocal_rank,
    }


def generate_pseudo_pairs(
    *,
    mapping: np.ndarray,
    source_words: tuple[str, ...],
    target_words: tuple[str, ...],
    source_embeddings: EmbeddingTable,
    target_embeddings: EmbeddingTable,
    neighbors: int,
    batch_size: int,
) -> tuple[BilingualPair, ...]:
    source_vectors = np.stack([source_embeddings.vector(word) for word in source_words])
    target_vectors = np.stack([target_embeddings.vector(word) for word in target_words])
    return build_mutual_csls_dictionary(
        source_words,
        align_vectors(source_vectors, mapping),
        target_words,
        target_vectors,
        neighbors=neighbors,
        batch_size=batch_size,
    )


def main() -> None:
    args = parse_args()
    if args.max_iterations < 0:
        raise ValueError("max-iterations must not be negative")
    if args.csls_neighbors < 1:
        raise ValueError("csls-neighbors must be positive")
    if args.csls_reference_size < args.csls_neighbors:
        raise ValueError("CSLS reference size must be at least csls-neighbors")
    if args.pseudo_source_size < args.csls_neighbors:
        raise ValueError("pseudo-source-size must be at least csls-neighbors")
    if args.pseudo_target_size < args.csls_neighbors:
        raise ValueError("pseudo-target-size must be at least csls-neighbors")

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
    seed_pairs, validation_pairs = split_pairs_by_source(
        train.pairs,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    validate_disjoint_splits(seed_pairs, validation_pairs)

    excluded_sources = {pair.source for pair in train_raw}
    excluded_sources.update(pair.source for pair in test_raw)
    pseudo_source_words = tuple(
        word
        for word in source_embeddings.words[: args.pseudo_source_size]
        if word not in excluded_sources
    )
    pseudo_target_words = target_embeddings.words[: args.pseudo_target_size]
    if min(len(pseudo_source_words), len(pseudo_target_words)) < args.csls_neighbors:
        raise ValueError("not enough unlabelled vocabulary for CSLS refinement")

    reference_size = min(args.csls_reference_size, len(source_embeddings))
    source_references = source_embeddings.vectors[:reference_size]
    validation_gold = group_gold_translations(validation_pairs)

    mapping = fit_mapping(seed_pairs, source_embeddings, target_embeddings)
    baseline = evaluate_csls(
        mapping=mapping,
        query_gold=validation_gold,
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        source_reference_vectors=source_references,
        batch_size=args.batch_size,
        csls_neighbors=args.csls_neighbors,
    )
    validation_history = [
        {
            "iteration": 0,
            "training_pairs": len(seed_pairs),
            "pseudo_pairs": 0,
            **metric_summary(baseline),
        }
    ]
    print(
        f"validation iteration 0: "
        f"P@1={baseline.precision_at_1:.4f}, "
        f"P@5={baseline.precision_at_5:.4f}, "
        f"MRR={baseline.mean_reciprocal_rank:.4f}",
        flush=True,
    )

    best_iteration = 0
    for iteration in range(1, args.max_iterations + 1):
        pseudo_pairs = generate_pseudo_pairs(
            mapping=mapping,
            source_words=pseudo_source_words,
            target_words=pseudo_target_words,
            source_embeddings=source_embeddings,
            target_embeddings=target_embeddings,
            neighbors=args.csls_neighbors,
            batch_size=args.batch_size,
        )
        print(f"iteration {iteration}: generated {len(pseudo_pairs)} mutual pairs")
        if len(pseudo_pairs) < args.csls_neighbors:
            break

        mapping = fit_mapping(pseudo_pairs, source_embeddings, target_embeddings)
        validation = evaluate_csls(
            mapping=mapping,
            query_gold=validation_gold,
            source_embeddings=source_embeddings,
            target_embeddings=target_embeddings,
            source_reference_vectors=source_references,
            batch_size=args.batch_size,
            csls_neighbors=args.csls_neighbors,
        )
        validation_history.append(
            {
                "iteration": iteration,
                "training_pairs": len(pseudo_pairs),
                "pseudo_pairs": len(pseudo_pairs),
                **metric_summary(validation),
            }
        )
        print(
            f"validation iteration {iteration}: "
            f"P@1={validation.precision_at_1:.4f}, "
            f"P@5={validation.precision_at_5:.4f}, "
            f"MRR={validation.mean_reciprocal_rank:.4f}",
            flush=True,
        )
        if (
            validation.mean_reciprocal_rank
            > validation_history[best_iteration]["mean_reciprocal_rank"]
        ):
            best_iteration = iteration

    full_mapping = fit_mapping(train.pairs, source_embeddings, target_embeddings)
    for _ in range(best_iteration):
        pseudo_pairs = generate_pseudo_pairs(
            mapping=full_mapping,
            source_words=pseudo_source_words,
            target_words=pseudo_target_words,
            source_embeddings=source_embeddings,
            target_embeddings=target_embeddings,
            neighbors=args.csls_neighbors,
            batch_size=args.batch_size,
        )
        if len(pseudo_pairs) < args.csls_neighbors:
            break
        full_mapping = fit_mapping(pseudo_pairs, source_embeddings, target_embeddings)

    test_gold = group_gold_translations(test.pairs)
    final = evaluate_csls(
        mapping=full_mapping,
        query_gold=test_gold,
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        source_reference_vectors=source_references,
        batch_size=args.batch_size,
        csls_neighbors=args.csls_neighbors,
    )
    print(
        f"final test after selected iteration {best_iteration}: "
        f"P@1={final.precision_at_1:.4f}, "
        f"P@5={final.precision_at_5:.4f}, "
        f"MRR={final.mean_reciprocal_rank:.4f}",
        flush=True,
    )

    summary = {
        "method": "supervised orthogonal Procrustes with CSLS self-learning",
        "selection_metric": "validation mean reciprocal rank",
        "random_seed": args.seed,
        "validation_fraction_by_source": args.validation_fraction,
        "validation_queries": len(validation_gold),
        "validation_seed_pairs": len(seed_pairs),
        "full_training_pairs": train.retained_pairs,
        "test_queries": len(test_gold),
        "english_candidates": len(target_embeddings),
        "excluded_labeled_source_words_from_pseudo_dictionary": len(excluded_sources),
        "pseudo_source_vocabulary": len(pseudo_source_words),
        "pseudo_target_vocabulary": len(pseudo_target_words),
        "csls_neighbors": args.csls_neighbors,
        "csls_source_reference_vocabulary": reference_size,
        "validation_history": validation_history,
        "selected_refinement_iterations": best_iteration,
        "final_test": {
            "refinement_iterations": best_iteration,
            **metric_summary(final),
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
