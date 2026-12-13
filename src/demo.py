"""Run a small synthetic demo of Albanian-English embedding alignment."""

import csv
from pathlib import Path

import numpy as np

from .alignment import align_vectors, learn_orthogonal_mapping, nearest_neighbor

DICTIONARY_PATH = Path(__file__).parents[1] / "data" / "sample_seed_dictionary.csv"
RANDOM_SEED = 42
EMBEDDING_DIMENSION = 5


def load_word_pairs() -> list[dict[str, str]]:
    """Load the sample bilingual dictionary used by the demo."""
    with DICTIONARY_PATH.open(encoding="utf-8", newline="") as dictionary_file:
        return list(csv.DictReader(dictionary_file))


def create_synthetic_embeddings(pair_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Create two equivalent embedding spaces separated by a rotation."""
    random = np.random.default_rng(RANDOM_SEED)
    albanian_vectors = random.normal(size=(pair_count, EMBEDDING_DIMENSION))
    rotation, _ = np.linalg.qr(
        random.normal(size=(EMBEDDING_DIMENSION, EMBEDDING_DIMENSION))
    )
    english_vectors = albanian_vectors @ rotation
    return albanian_vectors, english_vectors


def main() -> None:
    pairs = load_word_pairs()
    albanian_vectors, english_vectors = create_synthetic_embeddings(len(pairs))

    training_indices = [index for index, pair in enumerate(pairs) if pair["split"] == "train"]
    test_indices = [index for index, pair in enumerate(pairs) if pair["split"] == "test"]

    mapping = learn_orthogonal_mapping(
        albanian_vectors[training_indices],
        english_vectors[training_indices],
    )
    english_words = [pair["english"] for pair in pairs]

    correct_predictions = 0
    print("Synthetic Albanian-English alignment demo")
    print(f"Training pairs: {len(training_indices)} | Test pairs: {len(test_indices)}\n")

    for index in test_indices:
        aligned_vector = align_vectors(albanian_vectors[index : index + 1], mapping)[0]
        prediction, similarity = nearest_neighbor(
            aligned_vector,
            english_vectors,
            english_words,
        )
        expected = pairs[index]["english"]
        correct_predictions += prediction == expected
        print(
            f"{pairs[index]['albanian']} -> {prediction} "
            f"(expected: {expected}, cosine: {similarity:.3f})"
        )

    precision_at_one = correct_predictions / len(test_indices)
    print(f"\nToy Precision@1: {precision_at_one:.0%}")
    print("For the trained fastText model, run python -m scripts.translate aeroport")


if __name__ == "__main__":
    main()

