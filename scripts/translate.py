"""Look up Albanian words with the saved, validation-selected CSLS model."""

import argparse
from pathlib import Path

import numpy as np

from src.alignment import align_vectors, normalize_rows
from src.embedding_loader import load_fasttext_vectors
from src.evaluation import compute_csls_candidate_density, top_candidate_indices

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("words", nargs="+")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--model", type=Path, default=ROOT / "models/selected_model.npz")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("train the model first with python -m scripts.rcsls.compare_rcsls")
    with np.load(args.model, allow_pickle=False) as model:
        mapping = model["mapping"]
        vocab_size = int(model["vocab_size"])
        reference_size = int(model["reference_size"])
        neighbors = int(model["neighbors"])
    source = load_fasttext_vectors(args.data_dir / f"wiki.sq.{vocab_size}.vec")
    target = load_fasttext_vectors(args.data_dir / f"wiki.en.{vocab_size}.vec")
    references = align_vectors(source.vectors[:reference_size], mapping)
    density = compute_csls_candidate_density(references, target.vectors, neighbors=neighbors)
    candidates = normalize_rows(target.vectors)
    for word in args.words:
        if word not in source:
            print(f"{word}: outside the Albanian vocabulary")
            continue
        query = normalize_rows(align_vectors(source.vector(word)[None, :], mapping))[0]
        scores = 2 * (candidates @ query) - density
        print(f"{word}: " + ", ".join(target.words[i] for i in top_candidate_indices(scores)))


if __name__ == "__main__":
    main()
