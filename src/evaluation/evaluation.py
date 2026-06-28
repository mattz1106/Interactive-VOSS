"""
Voice-Guided Video Segmentation – Evaluation Module
=====================================================

Quantitative metrics for comparing segmentation modes:
  - Baseline (MicroSAM auto, no guidance)
  - Text-guided (prompt extraction + MicroSAM + SAM 2 propagation)
  - Voice-guided (Whisper STT + prompt extraction + MicroSAM + SAM 2 propagation)

Metrics
-------
  - IoU / Dice per frame
  - J&F score  (Jaccard + boundary F-measure, standard R-VOS metric)
  - Temporal consistency  (IoU between consecutive frame masks)
  - Human correction rate
  - Instance count comparison
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


# ===================================================================
# Per-frame metrics
# ===================================================================

def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-Union between two binary masks.

    Edge case: if both masks are entirely empty (true negative),
    returns 1.0 — the prediction correctly identifies no foreground.
    If only one mask is empty, returns 0.0.
    """
    p = (pred > 0.5).astype(bool).ravel()
    g = (gt > 0.5).astype(bool).ravel()
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0  # both empty — correct true negative
    return float(inter / union)


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice coefficient (F1) between two binary masks."""
    p = (pred > 0.5).astype(bool).ravel()
    g = (gt > 0.5).astype(bool).ravel()
    inter = np.logical_and(p, g).sum()
    total = p.sum() + g.sum()
    return float(2 * inter / total) if total > 0 else 0.0


def compute_boundary_f(
    pred: np.ndarray,
    gt: np.ndarray,
    boundary_width: int = 2,
) -> float:
    """Boundary F-measure: precision/recall of contour pixels.

    Used in J&F metric for video object segmentation evaluation.
    """
    def _boundary(mask: np.ndarray, width: int) -> np.ndarray:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (width * 2 + 1, width * 2 + 1),
        )
        eroded = cv2.erode(mask.astype(np.uint8), kernel)
        return (mask.astype(np.uint8) - eroded).astype(bool)

    pred_b = _boundary((pred > 0.5).astype(np.uint8), boundary_width)
    gt_b = _boundary((gt > 0.5).astype(np.uint8), boundary_width)

    if pred_b.sum() == 0 and gt_b.sum() == 0:
        return 1.0
    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return 0.0

    # Dilate boundaries slightly for proximity matching
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (boundary_width * 2 + 1, boundary_width * 2 + 1),
    )
    pred_dilated = cv2.dilate(pred_b.astype(np.uint8), kernel).astype(bool)
    gt_dilated = cv2.dilate(gt_b.astype(np.uint8), kernel).astype(bool)

    precision = float(np.logical_and(pred_b, gt_dilated).sum() / pred_b.sum())
    recall = float(np.logical_and(gt_b, pred_dilated).sum() / gt_b.sum())

    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def compute_jf(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Compute J&F score (standard R-VOS metric).

    J = region Jaccard (IoU)
    F = boundary F-measure
    J&F = (J + F) / 2
    """
    j = compute_iou(pred, gt)
    f = compute_boundary_f(pred, gt)
    return {"J": round(j, 4), "F": round(f, 4), "J&F": round((j + f) / 2, 4)}


# ===================================================================
# Temporal consistency
# ===================================================================

def temporal_consistency(
    masks: Dict[int, List[np.ndarray]],
) -> Dict[str, Any]:
    """Measure temporal consistency across video frames.

    Computes IoU between masks on consecutive frames — higher values
    indicate smoother, more temporally coherent segmentation.

    Parameters
    ----------
    masks : dict
        ``{frame_idx: [mask, ...]}`` from SAM 2 propagation.

    Returns
    -------
    dict with ``per_frame_iou``, ``mean_iou``, ``std_iou``.
    """
    indices = sorted(masks.keys())
    if len(indices) < 2:
        return {"per_frame_iou": [], "mean_iou": 0.0, "std_iou": 0.0}

    ious: List[float] = []
    for i in range(len(indices) - 1):
        curr_idx, next_idx = indices[i], indices[i + 1]
        curr = _merge_masks(masks[curr_idx])
        nxt = _merge_masks(masks[next_idx])

        if curr.shape != nxt.shape:
            nxt = cv2.resize(nxt, (curr.shape[1], curr.shape[0]))

        ious.append(compute_iou(curr, nxt))

    return {
        "per_frame_iou": [round(v, 4) for v in ious],
        "mean_iou": round(float(np.mean(ious)), 4),
        "std_iou": round(float(np.std(ious)), 4),
    }


def _merge_masks(masks: List[np.ndarray]) -> np.ndarray:
    """Merge a list of binary masks into a single union mask."""
    if not masks:
        return np.zeros((1, 1), dtype=np.uint8)
    result = masks[0].copy()
    for m in masks[1:]:
        result = np.maximum(result, m)
    return result


# ===================================================================
# Statistical Testing
# ===================================================================

def bootstrap_ci(
    values: List[float],
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute bootstrap confidence interval for the mean.

    Returns dict with 'mean', 'ci_lower', 'ci_upper', 'ci_level'.
    """
    if not values or len(values) < 2:
        m = float(np.mean(values)) if values else 0.0
        return {"mean": round(m, 4), "ci_lower": round(m, 4),
                "ci_upper": round(m, 4), "ci_level": confidence}

    arr = np.array(values)
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        rng.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    alpha = 1 - confidence
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return {
        "mean": round(float(arr.mean()), 4),
        "ci_lower": round(lo, 4),
        "ci_upper": round(hi, 4),
        "ci_level": confidence,
    }


def paired_significance_test(
    group_a: List[float],
    group_b: List[float],
    test_type: str = "wilcoxon",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Run a non-parametric significance test.

    Parameters
    ----------
    group_a, group_b : Lists of metric values.
    test_type : 'wilcoxon' (paired, equal length) or
                'mannwhitneyu' (unpaired, may differ in length).
    alpha : Significance level.

    Returns dict with 'statistic', 'p_value', 'significant', 'test',
    'effect_size' (rank-biserial r for Mann-Whitney).
    """
    from scipy import stats as sp_stats

    a = np.array(group_a)
    b = np.array(group_b)

    result: Dict[str, Any] = {
        "test": test_type,
        "n_a": len(a),
        "n_b": len(b),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "alpha": alpha,
    }

    try:
        if test_type == "wilcoxon":
            if len(a) != len(b):
                result["error"] = "Wilcoxon requires equal-length paired samples"
                return result
            diffs = a - b
            if np.all(diffs == 0):
                result["statistic"] = 0.0
                result["p_value"] = 1.0
                result["significant"] = False
                return result
            stat, p = sp_stats.wilcoxon(a, b)
            result["statistic"] = round(float(stat), 4)
            result["p_value"] = round(float(p), 6)
        elif test_type == "mannwhitneyu":
            stat, p = sp_stats.mannwhitneyu(a, b, alternative="two-sided")
            result["statistic"] = round(float(stat), 4)
            result["p_value"] = round(float(p), 6)
            # Effect size: rank-biserial correlation
            n1, n2 = len(a), len(b)
            result["effect_size_r"] = round(1 - 2 * stat / (n1 * n2), 4)
        else:
            result["error"] = f"Unknown test type: {test_type}"
            return result

        result["significant"] = result["p_value"] < alpha
    except Exception as exc:
        result["error"] = str(exc)

    return result


# ===================================================================
# Word Error Rate (WER) for Whisper evaluation
# ===================================================================

def compute_wer(reference: str, hypothesis: str) -> Dict[str, Any]:
    """Compute Word Error Rate between reference and hypothesis text.

    WER = (S + D + I) / N
    where S = substitutions, D = deletions, I = insertions,
    N = number of words in reference.

    Uses dynamic programming (edit distance at word level).
    """
    ref_words = reference.lower().strip().split()
    hyp_words = hypothesis.lower().strip().split()
    n = len(ref_words)
    m = len(hyp_words)

    if n == 0:
        return {
            "wer": 1.0 if m > 0 else 0.0,
            "substitutions": 0, "deletions": 0, "insertions": m,
            "ref_length": 0, "hyp_length": m,
        }

    # DP table
    d = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        d[i, 0] = i
    for j in range(m + 1):
        d[0, j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i, j] = d[i - 1, j - 1]
            else:
                d[i, j] = min(
                    d[i - 1, j] + 1,      # deletion
                    d[i, j - 1] + 1,      # insertion
                    d[i - 1, j - 1] + 1,  # substitution
                )

    # Backtrace to count S, D, I
    i, j = n, m
    subs, dels, ins = 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_words[i - 1] == hyp_words[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + 1:
            subs += 1
            i -= 1
            j -= 1
        elif j > 0 and d[i, j] == d[i, j - 1] + 1:
            ins += 1
            j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dels += 1
            i -= 1
        else:
            break

    wer = (subs + dels + ins) / n
    return {
        "wer": round(wer, 4),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_length": n,
        "hyp_length": m,
        "correct": n - subs - dels,
    }


def compute_wer_batch(
    pairs: List[Tuple[str, str]],
) -> Dict[str, Any]:
    """Compute WER over multiple (reference, hypothesis) pairs.

    Returns per-pair results plus aggregate statistics.
    """
    results = []
    total_ref = 0
    total_errors = 0

    for ref, hyp in pairs:
        r = compute_wer(ref, hyp)
        results.append({**r, "reference": ref, "hypothesis": hyp})
        total_ref += r["ref_length"]
        total_errors += r["substitutions"] + r["deletions"] + r["insertions"]

    aggregate_wer = total_errors / total_ref if total_ref > 0 else 0.0
    per_pair_wers = [r["wer"] for r in results]

    return {
        "per_pair": results,
        "aggregate_wer": round(aggregate_wer, 4),
        "mean_wer": round(float(np.mean(per_pair_wers)), 4) if per_pair_wers else 0.0,
        "std_wer": round(float(np.std(per_pair_wers)), 4) if per_pair_wers else 0.0,
        "n_pairs": len(pairs),
        "total_ref_words": total_ref,
        "total_errors": total_errors,
    }


# ===================================================================
# Intra-rater reliability (single expert, multiple sessions)
# ===================================================================

def intra_rater_agreement(
    session_a_masks: Dict[int, List[np.ndarray]],
    session_b_masks: Dict[int, List[np.ndarray]],
) -> Dict[str, Any]:
    """Measure agreement between two annotation sessions by the same rater.

    Computes per-frame IoU between session A and session B masks on
    the same frames, treating one session as "ground truth" for the other.

    This is critical when only a single expert is available: it
    demonstrates that the expert's annotations are reproducible.
    """
    common_frames = sorted(set(session_a_masks.keys()) & set(session_b_masks.keys()))
    if not common_frames:
        return {"n_frames": 0, "mean_iou": 0.0, "error": "no overlapping frames"}

    ious = []
    dices = []
    instance_diffs = []

    for idx in common_frames:
        a = _merge_masks(session_a_masks[idx])
        b = _merge_masks(session_b_masks[idx])
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]))
        ious.append(compute_iou(a, b))
        dices.append(compute_dice(a, b))
        instance_diffs.append(abs(len(session_a_masks[idx]) - len(session_b_masks[idx])))

    return {
        "n_frames": len(common_frames),
        "per_frame_iou": [round(v, 4) for v in ious],
        "mean_iou": round(float(np.mean(ious)), 4),
        "std_iou": round(float(np.std(ious)), 4),
        "mean_dice": round(float(np.mean(dices)), 4),
        "mean_instance_diff": round(float(np.mean(instance_diffs)), 2),
        "iou_ci": bootstrap_ci(ious),
    }


def intra_rater_from_repeated_runs(
    runs: List[Dict[int, List[np.ndarray]]],
) -> Dict[str, Any]:
    """Measure intra-rater reliability across N repeated annotation runs.

    For each pair of runs, computes agreement. Reports mean agreement
    across all pairs, providing a measure of annotation stability.
    """
    if len(runs) < 2:
        return {"error": "need at least 2 runs", "n_runs": len(runs)}

    pair_results = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            agreement = intra_rater_agreement(runs[i], runs[j])
            pair_results.append({
                "run_a": i, "run_b": j,
                "mean_iou": agreement["mean_iou"],
                "mean_dice": agreement["mean_dice"],
                "n_frames": agreement["n_frames"],
            })

    all_ious = [p["mean_iou"] for p in pair_results]
    return {
        "n_runs": len(runs),
        "n_pairs": len(pair_results),
        "pair_results": pair_results,
        "overall_mean_iou": round(float(np.mean(all_ious)), 4),
        "overall_std_iou": round(float(np.std(all_ious)), 4),
        "overall_iou_ci": bootstrap_ci(all_ious) if len(all_ious) >= 2 else None,
    }
