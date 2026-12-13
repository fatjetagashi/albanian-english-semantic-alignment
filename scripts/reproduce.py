"""Reproduce the data checks, comparisons, uncertainty analysis and seed study."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.download_data import DICTIONARIES, FASTTEXT_URLS

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    environment = os.environ.copy()
    environment.setdefault("OPENBLAS_NUM_THREADS", "4")
    output = ROOT / "results/generated"
    output.mkdir(parents=True, exist_ok=True)

    def run(module: str, *arguments: str) -> None:
        subprocess.run(
            [sys.executable, "-m", module, *arguments],
            cwd=ROOT, env=environment, check=True,
        )

    if not args.skip_download:
        run("scripts.download_data", "--include-embeddings")
    resources = {name: details[0] for name, details in DICTIONARIES.items()}
    resources.update({
        f"wiki.{language}.100000.vec": url
        for language, url in FASTTEXT_URLS.items()
    })
    manifest = []
    for name, url in resources.items():
        path = ROOT / "data/raw" / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest.append({
            "file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "source_url": url,
            "bytes": path.stat().st_size,
            "sha256": digest,
        })
    (ROOT / "results/data_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    run("scripts.inspect_data")
    run("scripts.prepare_data")
    run("scripts.procrustes_csls.run_alignment", "--retrieval-metric", "cosine")
    run("scripts.rcsls.compare_rcsls", "--output", str(output / "rcsls_comparison.json"))
    run("scripts.procrustes_csls.compare_training_sizes")
    run("scripts.muse_self_learning.compare_refinement")
    run(
        "scripts.procrustes_csls.compare_retrieval_methods",
        "--output", str(output / "retrieval_method_comparison.json"),
    )
    seed_rows = []
    for seed in (42, 7, 101, 2026):
        seed_output = output if seed == 42 else output / f"seed-{seed}"
        if seed != 42:
            run(
                "scripts.procrustes_csls.compare_training_sizes",
                "--seed", str(seed), "--output-dir", str(seed_output),
            )
        results = json.loads(
            (seed_output / "training_size_comparison.json").read_text(encoding="utf-8")
        )
        seed_rows.extend({"seed": seed, **row} for row in results["results"])
    with (ROOT / "results/training_size_seeds.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(seed_rows[0]))
        writer.writeheader()
        writer.writerows(seed_rows)
    for name in (
        "rcsls_comparison.json", "rcsls_comparison_queries.csv",
        "refinement_comparison.json", "retrieval_method_comparison.json",
        "training_size_comparison.json", "training_size_comparison.csv",
    ):
        shutil.copy2(output / name, ROOT / "results" / name)
    run("scripts.analyze_predictions", "--output", str(ROOT / "results/query_analysis.json"))
    run("scripts.improve_alignment")
    run("scripts.plot_results")
    print("All experiment outputs are available in results/.", flush=True)


if __name__ == "__main__":
    main()
