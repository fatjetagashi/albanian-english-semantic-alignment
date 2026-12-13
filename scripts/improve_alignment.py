"""Select simple alignment improvements on validation, then evaluate on MUSE test.

Two preparation choices, two mappings and four spelling bonuses make 16
validation settings. RCSLS keeps the earlier validation choice: rate 25, 10
updates. Test answers are loaded only after the new setting is selected.
"""

import argparse
import csv
import json
import platform
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.rcsls.compare_rcsls import metric_summary
from src.alignment import align_vectors, learn_orthogonal_mapping, prepare_vectors
from src.dictionary_loader import filter_dictionary, load_muse_dictionary, validate_disjoint_splits
from src.embedding_loader import load_fasttext_vectors
from src.evaluation import compute_csls_candidate_density, evaluate_translation_retrieval
from src.experiments import split_pairs_by_source
from src.preprocessing import build_training_matrices, group_gold_translations
from src.rcsls import fit_rcsls
from src.uncertainty import paired_gain_intervals

ROOT = Path(__file__).resolve().parents[1]
BONUSES = (0.0, 0.1, 0.2, 0.4)


def fit_mapping(pairs, source, target, method):
    """Fit either the closed-form baseline or its RCSLS refinement."""
    x, y = build_training_matrices(pairs, source, target)
    mapping = learn_orthogonal_mapping(x, y)
    if method == "rcsls":
        mapping = fit_rcsls(
            x, y, source.vectors[:10_000], target.vectors[:10_000],
            initial_mapping=mapping, neighbors=10, learning_rate=25,
            iterations=10, batch_size=128,
        ).mapping
    return mapping


def evaluate_bonuses(mapping, source, target, gold, bonuses):
    """Reuse one geometry and CSLS density while testing spelling weights."""
    references = align_vectors(source.vectors[:10_000], mapping)
    density = compute_csls_candidate_density(
        references, target.vectors, neighbors=10, batch_size=128,
    )
    words = tuple(gold)
    queries = align_vectors(np.stack([source.vector(w) for w in words]), mapping)
    return {
        bonus: evaluate_translation_retrieval(
            words, queries, target.words, target.vectors, gold,
            scoring="csls", source_reference_vectors=references,
            csls_neighbors=10, batch_size=128, spelling_bonus=bonus,
            csls_candidate_density=density,
        )
        for bonus in bonuses
    }


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "results/improvement_comparison.json")
    parser.add_argument("--model", type=Path, default=ROOT / "models/selected_model.npz")
    args = parser.parse_args()

    raw_source = load_fasttext_vectors(args.data_dir / "wiki.sq.100000.vec")
    raw_target = load_fasttext_vectors(args.data_dir / "wiki.en.100000.vec")
    raw_train = load_muse_dictionary(args.data_dir / "sq-en.0-5000.txt")
    train = filter_dictionary(raw_train, raw_source.word_to_index, raw_target.word_to_index)
    fitting, validation = split_pairs_by_source(train.pairs, validation_fraction=0.2, seed=42)
    validate_disjoint_splits(fitting, validation)
    validation_gold = group_gold_translations(validation)

    validation_rows = []
    best = None
    for center in (False, True):
        source = (replace(raw_source, vectors=prepare_vectors(raw_source.vectors, center=True))
                  if center else raw_source)
        target = (replace(raw_target, vectors=prepare_vectors(raw_target.vectors, center=True))
                  if center else raw_target)
        for method in ("procrustes", "rcsls"):
            mapping = fit_mapping(fitting, source, target, method)
            for bonus, evaluation in evaluate_bonuses(
                mapping, source, target, validation_gold, BONUSES,
            ).items():
                row = {"center": center, "mapping": method, "spelling_bonus": bonus,
                       **metric_summary(evaluation)}
                validation_rows.append(row)
                print(f"validation center={center} {method} bonus={bonus:g}: "
                      f"P@1={evaluation.precision_at_1:.4f}, "
                      f"MRR={evaluation.mean_reciprocal_rank:.4f}", flush=True)
                if best is None or row["mean_reciprocal_rank"] > best["mean_reciprocal_rank"]:
                    best = row

    selected = {key: best[key] for key in ("center", "mapping", "spelling_bonus")}
    print(f"selected before test: {selected}", flush=True)

    raw_test = load_muse_dictionary(args.data_dir / "sq-en.5000-6500.txt")
    validate_disjoint_splits(raw_train, raw_test)
    test = filter_dictionary(raw_test, raw_source.word_to_index, raw_target.word_to_index)
    gold = group_gold_translations(test.pairs)
    original_queries = len(group_gold_translations(raw_test))

    source, target = raw_source, raw_target
    baseline_mapping = fit_mapping(train.pairs, source, target, "rcsls")
    baseline = evaluate_bonuses(baseline_mapping, source, target, gold, (0.0,))[0.0]

    if selected["center"]:
        source = replace(raw_source, vectors=prepare_vectors(raw_source.vectors, center=True))
        target = replace(raw_target, vectors=prepare_vectors(raw_target.vectors, center=True))
    mapping = (baseline_mapping if not selected["center"] and selected["mapping"] == "rcsls"
               else fit_mapping(train.pairs, source, target, selected["mapping"]))
    evaluations = evaluate_bonuses(
        mapping, source, target, gold, tuple(dict.fromkeys((0.0, selected["spelling_bonus"]))),
    )
    embeddings_only = evaluations[0.0]
    final = evaluations[selected["spelling_bonus"]]

    args.model.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.model, mapping=mapping, method=selected["mapping"],
        center=selected["center"], spelling_bonus=selected["spelling_bonus"],
        vocab_size=100_000, reference_size=10_000, neighbors=10,
    )
    intervals = paired_gain_intervals(baseline, final)
    intervals["contrast"] = "validation-selected improvement minus uncentered RCSLS+CSLS"
    test_results = {"baseline_rcsls_csls": metric_summary(baseline),
                    "selected_without_spelling_bonus": metric_summary(embeddings_only),
                    "selected": metric_summary(final)}
    summary = {
        "selection_metric": "validation mean reciprocal rank",
        "random_seed": 42, "validation_fraction_by_source": 0.2,
        "validation_training_pairs": len(fitting), "validation_queries": len(validation_gold),
        "full_training_pairs": len(train.pairs), "test_queries": len(gold),
        "original_test_queries": original_queries, "english_candidates": len(target),
        "rcsls_learning_rate": 25, "rcsls_iterations": 10,
        "rcsls_negative_vocabulary": 10_000, "csls_source_reference_vocabulary": 10_000,
        "csls_neighbors": 10, "spelling_bonuses_tested": BONUSES,
        "validation": validation_rows, "selected_configuration": selected,
        "final_test": test_results, "paired_bootstrap": intervals,
        "all_original_queries_counting_exclusions_as_misses": {
            "precision_at_1": sum(p.best_gold_rank == 1 for p in final.predictions) / original_queries,
            "precision_at_5": sum(p.best_gold_rank <= 5 for p in final.predictions) / original_queries,
        },
        "limitations": [
            "Follow-up on a previously inspected benchmark, not a new external test.",
            "The existing vocabulary cutoff was informed by test coverage.",
            "Spelling is an auxiliary signal; gains are not purely semantic alignment gains.",
        ],
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "wall_seconds": round(perf_counter() - started, 2)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with args.output.with_name(args.output.stem + "_queries.csv").open(
        "w", encoding="utf-8", newline="",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "gold", "baseline_rank", "embeddings_only_rank",
                         "selected_rank", "baseline_top5", "selected_top5"])
        for left, middle, right in zip(
            baseline.predictions, embeddings_only.predictions, final.predictions, strict=True,
        ):
            writer.writerow([left.source, " | ".join(left.gold), left.best_gold_rank,
                             middle.best_gold_rank, right.best_gold_rank,
                             " | ".join(left.predicted), " | ".join(right.predicted)])
    print(json.dumps(test_results, indent=2), flush=True)
    print(f"saved {args.output} and {args.model}", flush=True)


if __name__ == "__main__":
    main()
