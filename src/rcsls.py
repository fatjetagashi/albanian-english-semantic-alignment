"""Supervised Relaxed CSLS mapping for bilingual word retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .alignment import learn_orthogonal_mapping, normalize_rows


@dataclass(frozen=True, slots=True)
class RCSLSFit:
    """Learned mapping and validation checkpoints from one RCSLS run."""

    mapping: np.ndarray
    loss_history: tuple[float, ...]
    checkpoint_mappings: dict[int, np.ndarray]
    checkpoint_losses: dict[int, float]
    accepted_iterations: int
    final_learning_rate: float


def _rcsls_loss_and_gradient(
    source_pairs: np.ndarray,
    target_pairs: np.ndarray,
    source_candidates: np.ndarray,
    target_candidates: np.ndarray,
    mapping: np.ndarray,
    *,
    neighbors: int,
    batch_size: int,
) -> tuple[float, np.ndarray]:
    """Calculate the RCSLS objective and its subgradient.

    The neighborhood terms use all supplied monolingual candidate vectors,
    following the extended RCSLS setup from Joulin et al. (2018).
    """
    pair_count = len(source_pairs)
    mapped_pairs = source_pairs @ mapping
    positive_scores = np.sum(mapped_pairs * target_pairs, axis=1)
    loss = -2.0 * float(np.sum(positive_scores))
    gradient = -2.0 * (source_pairs.T @ target_pairs)

    target_neighbor_total = 0.0
    for start in range(0, pair_count, batch_size):
        end = min(start + batch_size, pair_count)
        scores = mapped_pairs[start:end] @ target_candidates.T
        top_indices = np.argpartition(
            scores,
            kth=scores.shape[1] - neighbors,
            axis=1,
        )[:, -neighbors:]
        top_scores = np.take_along_axis(scores, top_indices, axis=1)
        target_neighbor_total += float(np.sum(top_scores))
        selected_target_sum = target_candidates[top_indices].sum(axis=1)
        gradient += source_pairs[start:end].T @ selected_target_sum / neighbors

    mapped_source_candidates = source_candidates @ mapping
    source_neighbor_total = 0.0
    for start in range(0, pair_count, batch_size):
        end = min(start + batch_size, pair_count)
        target_batch = target_pairs[start:end]
        scores = target_batch @ mapped_source_candidates.T
        top_indices = np.argpartition(
            scores,
            kth=scores.shape[1] - neighbors,
            axis=1,
        )[:, -neighbors:]
        top_scores = np.take_along_axis(scores, top_indices, axis=1)
        source_neighbor_total += float(np.sum(top_scores))
        selected_source_sum = source_candidates[top_indices].sum(axis=1)
        gradient += selected_source_sum.T @ target_batch / neighbors

    loss += (target_neighbor_total + source_neighbor_total) / neighbors
    return loss / pair_count, gradient / pair_count


def fit_rcsls(
    source_pairs: np.ndarray,
    target_pairs: np.ndarray,
    source_candidates: np.ndarray,
    target_candidates: np.ndarray,
    *,
    initial_mapping: np.ndarray | None = None,
    neighbors: int = 10,
    learning_rate: float = 1.0,
    iterations: int = 10,
    batch_size: int = 128,
    checkpoint_iterations: Sequence[int] = (),
) -> RCSLSFit:
    """Fit an unconstrained RCSLS map, initialized with supervised Procrustes.

    A backtracking step halves the learning rate whenever the full training
    objective rises. Checkpoints are retained only for requested iterations.
    """
    source = normalize_rows(source_pairs).astype(np.float32, copy=False)
    target = normalize_rows(target_pairs).astype(np.float32, copy=False)
    source_pool = normalize_rows(source_candidates).astype(np.float32, copy=False)
    target_pool = normalize_rows(target_candidates).astype(np.float32, copy=False)

    if source.shape != target.shape:
        raise ValueError("source and target training pairs must have equal shapes")
    if source.shape[1] != source_pool.shape[1]:
        raise ValueError("source pairs and candidates must share a dimension")
    if target.shape[1] != target_pool.shape[1]:
        raise ValueError("target pairs and candidates must share a dimension")
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target embedding dimensions must match")
    if neighbors < 1 or neighbors > len(source_pool) or neighbors > len(target_pool):
        raise ValueError("neighbors must fit both candidate vocabularies")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    requested_checkpoints = tuple(sorted(set(checkpoint_iterations)))
    if any(step < 1 or step > iterations for step in requested_checkpoints):
        raise ValueError("checkpoints must be within the requested iterations")

    if initial_mapping is None:
        mapping = learn_orthogonal_mapping(source, target).astype(
            np.float32,
            copy=False,
        )
    else:
        mapping = np.asarray(initial_mapping, dtype=np.float32).copy()
    expected_shape = (source.shape[1], target.shape[1])
    if mapping.shape != expected_shape:
        raise ValueError(f"initial mapping must have shape {expected_shape}")

    best_loss, best_gradient = _rcsls_loss_and_gradient(
        source,
        target,
        source_pool,
        target_pool,
        mapping,
        neighbors=neighbors,
        batch_size=batch_size,
    )
    if not np.isfinite(best_loss) or not np.all(np.isfinite(best_gradient)):
        raise ValueError("initial RCSLS objective is not finite")

    best_mapping = mapping.copy()
    loss_history = [best_loss]
    checkpoint_mappings: dict[int, np.ndarray] = {}
    checkpoint_losses: dict[int, float] = {}
    current_learning_rate = learning_rate
    accepted_iterations = 0
    attempts = 0
    max_attempts = iterations + 16
    proposed_mapping = best_mapping - current_learning_rate * best_gradient

    while accepted_iterations < iterations and attempts < max_attempts:
        attempts += 1
        proposed_loss, proposed_gradient = _rcsls_loss_and_gradient(
            source,
            target,
            source_pool,
            target_pool,
            proposed_mapping,
            neighbors=neighbors,
            batch_size=batch_size,
        )

        if (
            np.isfinite(proposed_loss)
            and np.all(np.isfinite(proposed_gradient))
            and (proposed_loss <= best_loss + 1e-7)
        ):
            best_mapping = proposed_mapping.copy()
            best_loss = proposed_loss
            best_gradient = proposed_gradient
            accepted_iterations += 1
            loss_history.append(best_loss)
            if accepted_iterations in requested_checkpoints:
                checkpoint_mappings[accepted_iterations] = best_mapping.copy()
                checkpoint_losses[accepted_iterations] = best_loss
            proposed_mapping = best_mapping - current_learning_rate * best_gradient
        else:
            current_learning_rate *= 0.5
            if current_learning_rate < 1e-5:
                break
            proposed_mapping = best_mapping - current_learning_rate * best_gradient

    return RCSLSFit(
        mapping=best_mapping,
        loss_history=tuple(loss_history),
        checkpoint_mappings=checkpoint_mappings,
        checkpoint_losses=checkpoint_losses,
        accepted_iterations=accepted_iterations,
        final_learning_rate=current_learning_rate,
    )
