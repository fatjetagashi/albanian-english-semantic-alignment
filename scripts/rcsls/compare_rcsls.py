"""Compare supervised RCSLS mapping with Procrustes on held-out data."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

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
from src.rcsls import fit_rcsls
from src.uncertainty import paired_gain_intervals

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def display_path(path: Path) -> str:
    """Return an artifact path relative to the project when possible."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--model", type=Path, default=PROJECT_ROOT / "models" / "selected_model.npz"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "rcsls_comparison.json",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=PROJECT_ROOT / "models" / "rcsls_mapping.npy",
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=PROJECT_ROOT / "results" / "generated" / "rcsls_predictions.csv",
    )
    parser.add_argument("--vocab-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csls-neighbors", type=int, default=10)
    parser.add_argument("--csls-reference-size", type=int, default=10_000)
    parser.add_argument("--rcsls-neighbors", type=int, default=10)
    parser.add_argument("--negative-vocabulary-size", type=int, default=10_000)
    parser.add_argument(
        "--learning-rates",
        type=float,
        nargs="+",
        default=[1.0, 10.0, 25.0, 50.0],
    )
    parser.add_argument(
        "--iterations",
        type=int,
        nargs="+",
        default=[10, 20],
    )
    return parser.parse_args()


def metric_summary(result: RetrievalEvaluation) -> dict[str, float | int]:
    return {
        "queries": result.query_count,
        "precision_at_1": result.precision_at_1,
        "precision_at_5": result.precision_at_5,
        "mean_reciprocal_rank": result.mean_reciprocal_rank,
    }


def write_predictions(path: Path, result: RetrievalEvaluation) -> None:
    """Save the final test predictions in a spreadsheet-friendly format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["albanian", "gold_english", "top_5", "best_gold_rank"])
        for prediction in result.predictions:
            writer.writerow(
                [
                    prediction.source,
                    " | ".join(prediction.gold),
                    " | ".join(prediction.predicted),
                    prediction.best_gold_rank,
                ]
            )


def evaluate_csls(
    *,
    mapping: np.ndarray,
    query_words: tuple[str, ...],
    gold_translations: dict[str, tuple[str, ...]],
    source_embeddings,
    target_embeddings,
    source_reference_vectors: np.ndarray,
    batch_size: int,
    csls_neighbors: int,
) -> RetrievalEvaluation:
    query_vectors = np.stack([source_embeddings.vector(word) for word in query_words])
    aligned_queries = align_vectors(query_vectors, mapping)
    aligned_references = align_vectors(source_reference_vectors, mapping)
    return evaluate_translation_retrieval(
        query_words,
        aligned_queries,
        target_embeddings.words,
        target_embeddings.vectors,
        gold_translations,
        batch_size=batch_size,
        scoring="csls",
        source_reference_vectors=aligned_references,
        csls_neighbors=csls_neighbors,
    )


def main() -> None:
    started = perf_counter()
    args = parse_args()
    if args.csls_neighbors < 1:
        raise ValueError("csls-neighbors must be positive")
    if args.csls_reference_size < args.csls_neighbors:
        raise ValueError("CSLS reference size must be at least csls-neighbors")
    if args.rcsls_neighbors < 1:
        raise ValueError("rcsls-neighbors must be positive")
    if any(not np.isfinite(rate) or rate <= 0 for rate in args.learning_rates):
        raise ValueError("learning rates must be positive")
    if any(count < 1 for count in args.iterations):
        raise ValueError("iteration counts must be positive")

    source_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.sq.{args.vocab_size}.vec"
    )
    target_embeddings = load_fasttext_vectors(
        args.data_dir / f"wiki.en.{args.vocab_size}.vec"
    )
    if source_embeddings.dimension != target_embeddings.dimension:
        raise ValueError("Albanian and English embedding dimensions do not match")

    raw_train = load_muse_dictionary(args.data_dir / "sq-en.0-5000.txt")
    raw_test = load_muse_dictionary(args.data_dir / "sq-en.5000-6500.txt")
    validate_disjoint_splits(raw_train, raw_test)
    train = filter_dictionary(
        raw_train,
        source_embeddings.word_to_index,
        target_embeddings.word_to_index,
    )
    test = filter_dictionary(
        raw_test,
        source_embeddings.word_to_index,
        target_embeddings.word_to_index,
    )
    training_pairs, validation_pairs = split_pairs_by_source(
        train.pairs,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    validate_disjoint_splits(training_pairs, validation_pairs)

    source_reference_size = min(args.csls_reference_size, len(source_embeddings))
    source_reference_vectors = source_embeddings.vectors[:source_reference_size]
    negative_vocabulary_size = min(
        args.negative_vocabulary_size,
        len(source_embeddings),
        len(target_embeddings),
    )
    if negative_vocabulary_size < args.rcsls_neighbors:
        raise ValueError("negative vocabulary must be at least rcsls-neighbors")
    source_negatives = source_embeddings.vectors[:negative_vocabulary_size]
    target_negatives = target_embeddings.vectors[:negative_vocabulary_size]

    validation_source, validation_target = build_training_matrices(
        training_pairs,
        source_embeddings,
        target_embeddings,
    )
    baseline_mapping = learn_orthogonal_mapping(validation_source, validation_target)
    validation_gold = group_gold_translations(validation_pairs)
    validation_words = tuple(validation_gold)
    baseline_validation = evaluate_csls(
        mapping=baseline_mapping,
        query_words=validation_words,
        gold_translations=validation_gold,
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        source_reference_vectors=source_reference_vectors,
        batch_size=args.batch_size,
        csls_neighbors=args.csls_neighbors,
    )
    baseline_metrics = metric_summary(baseline_validation)
    print(
        "validation Procrustes+CSLS: "
        f"P@1={baseline_validation.precision_at_1:.4f}, "
        f"P@5={baseline_validation.precision_at_5:.4f}, "
        f"MRR={baseline_validation.mean_reciprocal_rank:.4f}",
        flush=True,
    )

    max_iterations = max(args.iterations)
    checkpoint_iterations = tuple(sorted(set(args.iterations)))
    rcsls_candidates: list[dict[str, object]] = []
    best_rcsls_parameters: dict[str, int | float] | None = None
    best_rcsls_mrr = -1.0

    for rate in args.learning_rates:
        fit = fit_rcsls(
            validation_source,
            validation_target,
            source_negatives,
            target_negatives,
            initial_mapping=baseline_mapping,
            neighbors=args.rcsls_neighbors,
            learning_rate=rate,
            iterations=max_iterations,
            batch_size=args.batch_size,
            checkpoint_iterations=checkpoint_iterations,
        )
        for iteration in checkpoint_iterations:
            mapping = fit.checkpoint_mappings.get(iteration)
            if mapping is None:
                continue
            result = evaluate_csls(
                mapping=mapping,
                query_words=validation_words,
                gold_translations=validation_gold,
                source_embeddings=source_embeddings,
                target_embeddings=target_embeddings,
                source_reference_vectors=source_reference_vectors,
                batch_size=args.batch_size,
                csls_neighbors=args.csls_neighbors,
            )
            metrics = metric_summary(result)
            candidate = {
                "learning_rate": rate,
                "iterations": iteration,
                "training_rcsls_loss": fit.checkpoint_losses[iteration],
                **metrics,
            }
            rcsls_candidates.append(candidate)
            print(
                f"validation RCSLS lr={rate:g}, iterations={iteration}: "
                f"P@1={result.precision_at_1:.4f}, "
                f"P@5={result.precision_at_5:.4f}, "
                f"MRR={result.mean_reciprocal_rank:.4f}",
                flush=True,
            )
            if result.mean_reciprocal_rank > best_rcsls_mrr:
                best_rcsls_mrr = result.mean_reciprocal_rank
                best_rcsls_parameters = {
                    "learning_rate": rate,
                    "iterations": iteration,
                }

    if best_rcsls_parameters is None:
        raise RuntimeError("RCSLS did not produce a valid validation checkpoint")

    selected_method = (
        "rcsls"
        if best_rcsls_mrr > baseline_metrics["mean_reciprocal_rank"]
        else "procrustes_csls"
    )
    print(f"selected on validation MRR: {selected_method}", flush=True)

    full_source, full_target = build_training_matrices(
        train.pairs,
        source_embeddings,
        target_embeddings,
    )
    full_baseline_mapping = learn_orthogonal_mapping(full_source, full_target)
    final_fit = fit_rcsls(
        full_source,
        full_target,
        source_negatives,
        target_negatives,
        initial_mapping=full_baseline_mapping,
        neighbors=args.rcsls_neighbors,
        learning_rate=float(best_rcsls_parameters["learning_rate"]),
        iterations=int(best_rcsls_parameters["iterations"]),
        batch_size=args.batch_size,
    )
    final_rcsls_mapping = final_fit.mapping

    test_gold = group_gold_translations(test.pairs)
    test_words = tuple(test_gold)
    baseline_test = evaluate_csls(
        mapping=full_baseline_mapping,
        query_words=test_words,
        gold_translations=test_gold,
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        source_reference_vectors=source_reference_vectors,
        batch_size=args.batch_size,
        csls_neighbors=args.csls_neighbors,
    )
    rcsls_test = evaluate_csls(
        mapping=final_rcsls_mapping,
        query_words=test_words,
        gold_translations=test_gold,
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        source_reference_vectors=source_reference_vectors,
        batch_size=args.batch_size,
        csls_neighbors=args.csls_neighbors,
    )

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.model_output, final_rcsls_mapping)
    write_predictions(args.predictions_output, rcsls_test)

    test_metrics = {
        "procrustes_csls": metric_summary(baseline_test),
        "rcsls_csls": metric_summary(rcsls_test),
    }
    print(
        "final test Procrustes+CSLS: "
        f"P@1={baseline_test.precision_at_1:.4f}, "
        f"P@5={baseline_test.precision_at_5:.4f}, "
        f"MRR={baseline_test.mean_reciprocal_rank:.4f}",
        flush=True,
    )
    print(
        "final test RCSLS+CSLS: "
        f"P@1={rcsls_test.precision_at_1:.4f}, "
        f"P@5={rcsls_test.precision_at_5:.4f}, "
        f"MRR={rcsls_test.mean_reciprocal_rank:.4f}",
        flush=True,
    )

    summary = {
        "methods": ["supervised orthogonal Procrustes", "supervised RCSLS"],
        "retrieval_metric": "CSLS",
        "selection_metric": "validation mean reciprocal rank",
        "random_seed": args.seed,
        "validation_fraction_by_source": args.validation_fraction,
        "validation_training_pairs": len(training_pairs),
        "validation_queries": len(validation_words),
        "full_training_pairs": len(train.pairs),
        "test_queries": len(test_words),
        "english_candidates": len(target_embeddings),
        "csls_neighbors": args.csls_neighbors,
        "csls_source_reference_vocabulary": source_reference_size,
        "rcsls_neighbors": args.rcsls_neighbors,
        "rcsls_negative_vocabulary": negative_vocabulary_size,
        "rcsls_negative_vocabulary_sampling": "first frequency-ordered entries",
        "learning_rates_tested": args.learning_rates,
        "iteration_checkpoints_tested": checkpoint_iterations,
        "validation": {
            "procrustes_csls": baseline_metrics,
            "rcsls_candidates": rcsls_candidates,
            "best_rcsls_parameters": best_rcsls_parameters,
        },
        "selected_method": selected_method,
        "final_test": {
            "metrics": test_metrics,
            "method_selected_before_final_test": selected_method,
            "selected_rcsls_training_loss": final_fit.loss_history[-1],
        },
        "artifacts": {
            "mapping": display_path(args.model_output),
            "test_predictions": display_path(args.predictions_output),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trace = args.output.with_name(args.output.stem + "_queries.csv")
    with trace.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "source", "gold", "procrustes_rank", "rcsls_rank",
            "procrustes_top5", "rcsls_top5",
        ])
        paired_predictions = zip(
            baseline_test.predictions, rcsls_test.predictions, strict=True
        )
        for left, right in paired_predictions:
            writer.writerow([
                left.source, " | ".join(left.gold),
                left.best_gold_rank, right.best_gold_rank,
                " | ".join(left.predicted), " | ".join(right.predicted),
            ])
    summary["final_test"]["paired_bootstrap"] = paired_gain_intervals(
        baseline_test, rcsls_test, seed=args.seed
    )
    summary["final_test"]["accepted_rcsls_iterations"] = final_fit.accepted_iterations
    summary["runtime"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "batch_size": args.batch_size,
        "wall_seconds": round(perf_counter() - started, 2),
    }
    chosen = final_rcsls_mapping if selected_method == "rcsls" else full_baseline_mapping
    args.model.parent.mkdir(parents=True, exist_ok=True)
    with args.model.open("wb") as stream:
        np.savez(
            stream, mapping=chosen, method=selected_method,
            vocab_size=args.vocab_size, reference_size=source_reference_size,
            neighbors=args.csls_neighbors,
        )
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"saved comparison: {args.output}", flush=True)
    print(f"saved RCSLS mapping: {args.model_output}", flush=True)
    print(f"saved test predictions: {args.predictions_output}", flush=True)


if __name__ == "__main__":
    main()
