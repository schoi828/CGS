"""Segmentation metrics for sentence-index boundaries."""
from __future__ import annotations

import numpy as np


def _boundaries_to_mass(boundaries: list[int], n_sentences: int) -> list[int]:
    """Convert boundary indices to segment mass representation.

    Args:
        boundaries: Sorted list of sentence indices where segments begin.
        n_sentences: Total number of sentences.

    Returns:
        List of segment lengths (masses).
    """
    if not boundaries:
        return [n_sentences]

    bounds = sorted(set(boundaries))
    if bounds[0] != 0:
        bounds = [0] + bounds

    masses = []
    for i in range(len(bounds)):
        start = bounds[i]
        end = bounds[i + 1] if i + 1 < len(bounds) else n_sentences
        if end > start:
            masses.append(end - start)

    return masses


def _boundaries_to_labels(boundaries: list[int], n_sentences: int) -> np.ndarray:
    """Convert boundary indices to segment label array.

    Each sentence gets a segment ID (0, 1, 2, ...).
    """
    labels = np.zeros(n_sentences, dtype=int)
    bounds = sorted(set(boundaries))
    if bounds and bounds[0] != 0:
        bounds = [0] + bounds

    seg_id = 0
    for i in range(len(bounds)):
        start = bounds[i]
        end = bounds[i + 1] if i + 1 < len(bounds) else n_sentences
        labels[start:end] = seg_id
        seg_id += 1

    return labels


def pk(
    gt_boundaries: list[int],
    pred_boundaries: list[int],
    n_sentences: int,
    k: int | None = None,
) -> float:
    """Compute Pk metric (Beeferman et al., 1999).

    Pk measures the probability that two randomly chosen sentences
    k positions apart are incorrectly classified as being in the
    same/different segment.

    Args:
        gt_boundaries: Ground-truth boundary indices.
        pred_boundaries: Predicted boundary indices.
        n_sentences: Total number of sentences.
        k: Window size. If None, uses half of mean GT segment length.

    Returns:
        Pk score (lower is better, range [0, 1]).
    """
    if n_sentences < 2:
        return 0.0

    gt_labels = _boundaries_to_labels(gt_boundaries, n_sentences)
    pred_labels = _boundaries_to_labels(pred_boundaries, n_sentences)

    if k is None:
        gt_masses = _boundaries_to_mass(gt_boundaries, n_sentences)
        mean_seg_len = sum(gt_masses) / len(gt_masses) if gt_masses else n_sentences
        k = max(1, int(mean_seg_len / 2))

    errors = 0
    comparisons = 0
    for i in range(n_sentences - k):
        gt_same = gt_labels[i] == gt_labels[i + k]
        pred_same = pred_labels[i] == pred_labels[i + k]
        if gt_same != pred_same:
            errors += 1
        comparisons += 1

    return errors / comparisons if comparisons > 0 else 0.0


def window_diff(
    gt_boundaries: list[int],
    pred_boundaries: list[int],
    n_sentences: int,
    k: int | None = None,
) -> float:
    """Compute WindowDiff metric (Pevzner & Hearst, 2002).

    Counts differences in boundary counts within a sliding window.

    Args:
        gt_boundaries: Ground-truth boundary indices.
        pred_boundaries: Predicted boundary indices.
        n_sentences: Total number of sentences.
        k: Window size. If None, uses half of mean GT segment length.

    Returns:
        WindowDiff score (lower is better).
    """
    if n_sentences < 2:
        return 0.0

    # Build binary boundary arrays (1 at boundary positions)
    gt_binary = np.zeros(n_sentences, dtype=int)
    for b in gt_boundaries:
        if 0 < b < n_sentences:  # skip position 0 (not a boundary, it's start)
            gt_binary[b] = 1

    pred_binary = np.zeros(n_sentences, dtype=int)
    for b in pred_boundaries:
        if 0 < b < n_sentences:
            pred_binary[b] = 1

    if k is None:
        gt_masses = _boundaries_to_mass(gt_boundaries, n_sentences)
        mean_seg_len = sum(gt_masses) / len(gt_masses) if gt_masses else n_sentences
        k = max(1, int(mean_seg_len / 2))

    errors = 0
    comparisons = 0
    for i in range(n_sentences - k):
        gt_count = gt_binary[i + 1 : i + k + 1].sum()
        pred_count = pred_binary[i + 1 : i + k + 1].sum()
        if gt_count != pred_count:
            errors += 1
        comparisons += 1

    return errors / comparisons if comparisons > 0 else 0.0


def boundary_f1(
    gt_boundaries: list[int],
    pred_boundaries: list[int],
    tolerance: int = 2,
) -> dict[str, float]:
    """Compute boundary detection F1 with tolerance.

    A predicted boundary at position i is a true positive if a GT boundary
    exists at any position in [i - tolerance, i + tolerance].

    Args:
        gt_boundaries: Ground-truth boundary indices.
        pred_boundaries: Predicted boundary indices.
        tolerance: Matching tolerance in sentences.

    Returns:
        Dict with 'precision', 'recall', 'f1'.
    """
    if not pred_boundaries and not gt_boundaries:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_boundaries:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not gt_boundaries:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Skip position 0 — it's the start of the document, not a real boundary
    gt_set = set(b for b in gt_boundaries if b > 0)
    pred_set = set(b for b in pred_boundaries if b > 0)

    if not pred_set and not gt_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not gt_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Match predictions to GT (greedy, each GT boundary matched at most once)
    gt_matched = set()
    tp = 0
    for pred_b in sorted(pred_set):
        for gt_b in sorted(gt_set):
            if gt_b in gt_matched:
                continue
            if abs(pred_b - gt_b) <= tolerance:
                tp += 1
                gt_matched.add(gt_b)
                break

    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gt_set) if gt_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def boundary_similarity(
    gt_boundaries: list[int],
    pred_boundaries: list[int],
    n_sentences: int,
    n_t: int = 2,
) -> float:
    """Boundary Similarity B (Fournier, ACL 2013).

    B = 1 - BED / max_BED, where BED is boundary edit distance allowing
    near-miss transpositions within a window of n_t sentences. Range [0, 1],
    higher is better. This is the metric Freisinger et al. (Interspeech 2025,
    ICASSP 2026) report alongside F1 for AMI / lecture transcripts.

    BED components:
      - Insertion: predicted boundary not matched to any GT boundary (cost 1.0).
      - Deletion:  GT boundary not matched to any predicted boundary (cost 1.0).
      - Transposition: matched pair with shift d in (0, n_t], cost d/n_t.
      - Exact match: cost 0.

    Pairing is greedy by ascending GT boundary and nearest unmatched pred
    within the transposition window. Position 0 (document start) is excluded
    on both sides, consistent with our Pk / boundary_f1 conventions.

    Args:
        gt_boundaries: Ground-truth boundary sentence indices.
        pred_boundaries: Predicted boundary sentence indices.
        n_sentences: Total number of sentences in the document.
        n_t: Transposition window (default 2 sentences, per Fournier 2013 and Freisinger 2025).

    Returns:
        Boundary Similarity in [0, 1] (higher is better).
    """
    gt = sorted({b for b in gt_boundaries if 0 < b < n_sentences})
    pred = sorted({b for b in pred_boundaries if 0 < b < n_sentences})

    if not gt and not pred:
        return 1.0
    if not gt or not pred:
        return 0.0

    used_pred: set[int] = set()
    total_cost = 0.0

    for g in gt:
        best_p: int | None = None
        best_d = n_t + 1  # strictly greater than any in-window match
        for p in pred:
            if p in used_pred:
                continue
            d = abs(g - p)
            if d <= n_t and d < best_d:
                best_d = d
                best_p = p
        if best_p is not None:
            used_pred.add(best_p)
            total_cost += best_d / n_t if n_t > 0 else 0.0
        else:
            total_cost += 1.0  # deletion

    total_cost += sum(1.0 for p in pred if p not in used_pred)  # insertions

    max_edits = len(gt) + len(pred)
    if max_edits == 0:
        return 1.0
    return max(0.0, 1.0 - total_cost / max_edits)


def evaluate_document(
    gt_boundaries: list[int],
    pred_boundaries: list[int],
    n_sentences: int,
) -> dict[str, float]:
    """Compute all metrics for a single document.

    Returns:
        Dict with pk, wd, precision, recall, f1, b.
    """
    pk_score = pk(gt_boundaries, pred_boundaries, n_sentences)
    wd_score = window_diff(gt_boundaries, pred_boundaries, n_sentences)
    f1_scores = boundary_f1(gt_boundaries, pred_boundaries)
    b_score = boundary_similarity(gt_boundaries, pred_boundaries, n_sentences)

    return {
        "pk": round(pk_score, 4),
        "wd": round(wd_score, 4),
        **f1_scores,
        "b": round(b_score, 4),
    }
