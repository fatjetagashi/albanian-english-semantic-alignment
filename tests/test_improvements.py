import sys

import numpy as np
import pytest

from scripts.translate import main as translate
from src.alignment import align_vectors, prepare_vectors
from src.embedding_loader import load_fasttext_vectors
from src.evaluation import compute_csls_candidate_density, evaluate_translation_retrieval


def test_centering_preserves_a_known_cross_language_rotation():
    source = np.array([[3., 1.], [2., 4.], [-1., 2.], [1., -2.]])
    rotation = np.array([[0., -1.], [1., 0.]])
    centered = prepare_vectors(source, center=True)
    rotated = prepare_vectors(source @ rotation, center=True)
    np.testing.assert_allclose(centered @ rotation, rotated, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(centered, axis=1), 1)


def test_spelling_bonus_can_help_or_hurt_without_consulting_gold():
    arguments = (["gift"], np.array([[1., 0.]]), ("present", "gift"),
                 np.array([[1., 0.], [0., 1.]]))
    first_gold = evaluate_translation_retrieval(
        *arguments, {"gift": ["gift"]}, spelling_bonus=2,
    )
    other_gold = evaluate_translation_retrieval(
        *arguments, {"gift": ["present"]}, spelling_bonus=2,
    )
    assert first_gold.predictions[0].predicted == other_gold.predictions[0].predicted
    assert first_gold.precision_at_1 == 1
    assert other_gold.precision_at_1 == 0


@pytest.mark.parametrize("center", [False, True])
def test_saved_model_lookup_matches_evaluation(tmp_path, monkeypatch, capsys, center):
    source_path = tmp_path / "wiki.sq.4.vec"
    target_path = tmp_path / "wiki.en.4.vec"
    source_path.write_text("4 2\nacid 1 0\nlibër 0 1\nshtëpi -1 1\ngift 0 -1\n", encoding="utf-8")
    target_path.write_text("4 2\nbook 1 0\nacid 0 1\nhouse -1 1\ngift 0 -1\n", encoding="utf-8")
    mapping = np.eye(2)
    np.savez(tmp_path / "model.npz", mapping=mapping, vocab_size=4,
             reference_size=4, neighbors=2, center=center, spelling_bonus=2.)
    source = load_fasttext_vectors(source_path)
    target = load_fasttext_vectors(target_path)
    if center:
        source.vectors = prepare_vectors(source.vectors, center=True)
        target.vectors = prepare_vectors(target.vectors, center=True)
    references = align_vectors(source.vectors, mapping)
    arguments = (("acid",), align_vectors(source.vector("acid")[None, :], mapping),
                 target.words, target.vectors, {"acid": ["acid"]})
    expected = evaluate_translation_retrieval(
        *arguments, scoring="csls", source_reference_vectors=references,
        csls_neighbors=2, spelling_bonus=2.,
    )
    cached = evaluate_translation_retrieval(
        *arguments, scoring="csls", source_reference_vectors=references,
        csls_neighbors=2, spelling_bonus=2.,
        csls_candidate_density=compute_csls_candidate_density(references, target.vectors, neighbors=2),
    )
    assert cached == expected
    monkeypatch.setattr(sys, "argv", ["translate", "ACID", "--data-dir", str(tmp_path),
                                      "--model", str(tmp_path / "model.npz")])
    translate()
    assert capsys.readouterr().out.strip() == "ACID: " + ", ".join(expected.predictions[0].predicted)
