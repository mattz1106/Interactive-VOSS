"""
failure_analysis.py – Ablation & Failure Case Analysis
=======================================================

Investigates the worst-performing frames from the experiment results
and generates qualitative analysis for the dissertation.

Analysis
--------
  1. Identifies the N lowest-scoring frames (by cross-mode IoU / J&F)
  2. Extracts per-frame diagnostics: brightness, contrast, edge density,
     detection method, instance counts
  3. Correlates failure modes with frame properties
  4. Generates annotated failure case images
  5. Produces a LaTeX-ready summary and CSV of failure cases

Usage
-----
  python failure_analysis.py [--results results/experiment_results.json]
                             [--top-n 10]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.core.processor import (
    AIProcessor,
    create_overlay,
    preprocess_microscopy_frame,
)
from src import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
FAILURE_DIR = RESULTS_DIR / "failure_analysis"


def extract_frame_diagnostics(
    proc: AIProcessor,
    video_name: str,
    frame_idx: int,
) -> Dict[str, Any]:
    """Compute diagnostic features for a single frame."""
    vpath = proc.get_video_path(video_name)
    frame = proc.extract_frame(vpath, frame_idx)
    if frame is None:
        return {"error": "cannot read frame"}

    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    h, w = frame.shape[:2]

    # Basic stats
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))

    # Preprocessing effect (CLAHE)
    enhanced = preprocess_microscopy_frame(frame)
    enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
    enh_contrast = float(np.std(enh_gray))

    # Auto-segment instance count (baseline)
    auto_masks, _ = proc.segmenter.auto_segment(frame)
    auto_instance_count = len(auto_masks)

    # Spatial uniformity (how evenly distributed are bright pixels)
    quadrants = [
        gray[:h // 2, :w // 2],
        gray[:h // 2, w // 2:],
        gray[h // 2:, :w // 2],
        gray[h // 2:, w // 2:],
    ]
    q_means = [float(np.mean(q)) for q in quadrants]
    spatial_var = float(np.std(q_means))

    return {
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "enhanced_contrast": round(enh_contrast, 2),
        "edge_density": round(edge_density, 4),
        "auto_instances": auto_instance_count,
        "spatial_variance": round(spatial_var, 2),
        "quadrant_means": [round(q, 1) for q in q_means],
    }


def classify_failure(row: Dict, diag: Dict) -> List[str]:
    """Heuristic classification of why a frame performed poorly."""
    reasons = []

    if diag.get("brightness", 128) < 40:
        reasons.append("very_dark")
    elif diag.get("brightness", 128) < 70:
        reasons.append("dark")

    if diag.get("contrast", 50) < 20:
        reasons.append("low_contrast")

    if diag.get("auto_instances", 0) == 0:
        reasons.append("no_auto_instances")

    if diag.get("edge_density", 0) < 0.01:
        reasons.append("featureless")

    if row.get("baseline_instances", 0) == 0:
        reasons.append("baseline_empty")

    if row.get("guided_instances", 0) == 0:
        reasons.append("guided_empty")

    if diag.get("spatial_variance", 0) > 30:
        reasons.append("uneven_illumination")

    if row.get("baseline_instances", 0) > 50:
        reasons.append("over_segmented_baseline")

    if not reasons:
        reasons.append("unknown")

    return reasons


def generate_failure_images(
    proc: AIProcessor,
    failures: List[Dict],
) -> None:
    """Generate annotated failure case images."""
    img_dir = FAILURE_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    for i, fail in enumerate(failures):
        row = fail["row"]
        diag = fail["diagnostics"]
        reasons = fail["reasons"]

        vpath = proc.get_video_path(row["video"])
        frame = proc.extract_frame(vpath, row["frame_idx"])
        if frame is None:
            continue

        # Baseline overlay
        b_masks, _ = proc.segmenter.auto_segment(frame)
        b_boxes = proc._masks_to_boxes(b_masks)
        b_overlay = create_overlay(frame, b_masks, b_boxes) if b_masks else frame.copy()

        # Point-prompted overlay (centroids from baseline as simulated clicks)
        centroids = []
        if b_masks:
            for m in (b_masks if isinstance(b_masks, list) else [b_masks]):
                ys, xs = np.where(m > 0)
                if len(ys) > 0:
                    centroids.append((int(xs.mean()), int(ys.mean())))
        if centroids:
            g_masks = proc.segmenter.segment_with_points(
                frame, centroids, [1] * len(centroids)
            )
            g_boxes = proc._masks_to_boxes(g_masks)
            g_scores = [1.0] * len(g_masks)
        else:
            g_masks, g_boxes, g_scores = [], [], []
        g_overlay = create_overlay(frame, g_masks, g_boxes, g_scores) if g_masks else frame.copy()

        # Edge detection visualisation
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

        # 2x2 grid
        h, w = frame.shape[:2]
        canvas = np.ones((h * 2 + 80, w * 2 + 20, 3), dtype=np.uint8) * 255

        def _put(img, r, c):
            y_off = r * (h + 10) + 30
            x_off = c * (w + 10) + 5
            canvas[y_off:y_off + h, x_off:x_off + w] = img

        _put(frame, 0, 0)
        _put(b_overlay, 0, 1)
        _put(g_overlay, 1, 0)
        _put(edges_rgb, 1, 1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, "Original", (10, 22), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Baseline ({len(b_masks)} inst)", (w + 15, 22), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Point-prompted ({len(g_masks)} inst)", (10, h + 52), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Edge Map", (w + 15, h + 52), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # Reason annotation at the bottom
        reason_text = f"IoU={row['cross_iou']:.3f} | Reasons: {', '.join(reasons)}"
        cv2.putText(canvas, reason_text, (10, 2 * h + 70), font, 0.45, (180, 0, 0), 1, cv2.LINE_AA)

        diag_text = (
            f"bright={diag['brightness']:.0f} contrast={diag['contrast']:.0f} "
            f"instances={diag['auto_instances']} edges={diag['edge_density']:.3f}"
        )
        cv2.putText(canvas, diag_text, (10, 2 * h + 55), font, 0.4, (100, 100, 100), 1, cv2.LINE_AA)

        fname = f"failure_{i + 1:02d}_{row['video'][:15]}_f{row['frame_idx']}.png"
        fname = fname.replace(" ", "_")
        cv2.imwrite(str(img_dir / fname), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        print(f"  Saved {fname}")


def generate_failure_correlation_plots(failures: List[Dict]) -> None:
    """Plots correlating frame properties with IoU."""
    if not failures:
        return

    ious = [f["row"]["cross_iou"] for f in failures]
    brightness = [f["diagnostics"]["brightness"] for f in failures]
    contrast = [f["diagnostics"]["contrast"] for f in failures]
    edge_density = [f["diagnostics"]["edge_density"] for f in failures]
    auto_instances = [f["diagnostics"]["auto_instances"] for f in failures]

    sns.set_theme(style="whitegrid", font_scale=1.0)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].scatter(brightness, ious, s=20, alpha=0.6)
    axes[0, 0].set_xlabel("Brightness")
    axes[0, 0].set_ylabel("Cross-mode IoU")
    axes[0, 0].set_title("IoU vs. Brightness")

    axes[0, 1].scatter(contrast, ious, s=20, alpha=0.6, color="orange")
    axes[0, 1].set_xlabel("Contrast (std)")
    axes[0, 1].set_ylabel("Cross-mode IoU")
    axes[0, 1].set_title("IoU vs. Contrast")

    axes[1, 0].scatter(edge_density, ious, s=20, alpha=0.6, color="green")
    axes[1, 0].set_xlabel("Edge Density")
    axes[1, 0].set_ylabel("Cross-mode IoU")
    axes[1, 0].set_title("IoU vs. Edge Density")

    axes[1, 1].scatter(auto_instances, ious, s=20, alpha=0.6, color="red")
    axes[1, 1].set_xlabel("Auto Instance Count")
    axes[1, 1].set_ylabel("Cross-mode IoU")
    axes[1, 1].set_title("IoU vs. Auto Instances")

    fig.suptitle("Failure Analysis: Frame Properties vs. Segmentation Agreement", fontsize=13)
    fig.tight_layout()
    fig.savefig(str(FAILURE_DIR / "failure_correlations.pdf"), dpi=150)
    fig.savefig(str(FAILURE_DIR / "failure_correlations.png"), dpi=150)
    plt.close(fig)
    print("  Saved failure_correlations.{pdf,png}")


def generate_reason_distribution_plot(failures: List[Dict]) -> None:
    """Bar chart of failure reason frequencies."""
    reason_counts: Dict[str, int] = {}
    for f in failures:
        for r in f["reasons"]:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    if not reason_counts:
        return

    reasons = sorted(reason_counts.keys(), key=lambda k: reason_counts[k], reverse=True)
    counts = [reason_counts[r] for r in reasons]

    fig, ax = plt.subplots(figsize=(8, 4))
    colours = sns.color_palette("Reds_r", len(reasons))
    ax.barh(reasons, counts, color=colours)
    ax.set_xlabel("Count")
    ax.set_title("Failure Reason Distribution")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(str(FAILURE_DIR / "failure_reasons.pdf"), dpi=150)
    fig.savefig(str(FAILURE_DIR / "failure_reasons.png"), dpi=150)
    plt.close(fig)
    print("  Saved failure_reasons.{pdf,png}")


def generate_failure_latex_table(failures: List[Dict]) -> str:
    """LaTeX table summarising the top failure cases."""
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Top failure cases with lowest cross-mode IoU. "
        r"Failure reasons are diagnosed automatically from frame properties.}",
        r"  \label{tab:failure_cases}",
        r"  \begin{tabular}{r l r r r r l}",
        r"    \toprule",
        r"    \# & Video & Frame & IoU & Bright. & Contrast & Reasons \\",
        r"    \midrule",
    ]

    for i, f in enumerate(failures[:15]):
        row = f["row"]
        diag = f["diagnostics"]
        reasons = f["reasons"]
        vname = row["video"][:25].replace("_", r"\_")
        reason_str = ", ".join(reasons[:3])
        if len(reasons) > 3:
            reason_str += ", …"
        reason_str = reason_str.replace("_", r"\_")

        lines.append(
            f"    {i + 1} & {vname} & {row['frame_idx']} & "
            f"{row['cross_iou']:.3f} & {diag['brightness']:.0f} & "
            f"{diag['contrast']:.0f} & {reason_str} \\\\"
        )

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Analyse failure cases from experiment results.",
    )
    parser.add_argument(
        "--results", type=str,
        default=str(RESULTS_DIR / "experiment_results.json"),
        help="Path to experiment_results.json.",
    )
    parser.add_argument(
        "--top-n", type=int, default=20,
        help="Number of worst-performing frames to analyse.",
    )
    parser.add_argument(
        "--no-images", action="store_true",
        help="Skip generating failure case images (requires model loading).",
    )
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        print("Run 'python run_experiments.py' first.")
        sys.exit(1)

    with open(results_path) as f:
        data = json.load(f)

    frame_results = data.get("frame_results", [])
    if not frame_results:
        print("No frame results to analyse.")
        sys.exit(1)

    FAILURE_DIR.mkdir(parents=True, exist_ok=True)

    # Sort by J&F ascending (worst first)
    sorted_results = sorted(frame_results, key=lambda r: r.get("J&F", r.get("cross_iou", 0)))
    worst = sorted_results[:args.top_n]

    print(f"Analysing {len(worst)} worst-performing frames …\n")

    proc = AIProcessor()

    # Compute diagnostics and classify failures
    failures: List[Dict] = []
    for row in worst:
        diag = extract_frame_diagnostics(proc, row["video"], row["frame_idx"])
        reasons = classify_failure(row, diag)
        failures.append({
            "row": row,
            "diagnostics": diag,
            "reasons": reasons,
        })
        print(f"  {row['video'][:30]} f{row['frame_idx']:>5d} "
              f"IoU={row['cross_iou']:.3f}  reasons={reasons}")

    # Save full analysis as JSON
    json_path = FAILURE_DIR / "failure_analysis.json"
    with open(json_path, "w") as f:
        json.dump(failures, f, indent=2, default=str)
    print(f"\nSaved {json_path}")

    # CSV summary
    csv_path = FAILURE_DIR / "failure_summary.csv"
    import csv
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank", "video", "frame_idx", "cross_iou", "cross_JF",
            "brightness", "contrast", "edge_density", "auto_instances", "reasons",
        ])
        for i, fail in enumerate(failures):
            row = fail["row"]
            diag = fail["diagnostics"]
            writer.writerow([
                i + 1, row["video"], row["frame_idx"],
                row["cross_iou"], row.get("cross_JF", 0),
                diag["brightness"], diag["contrast"], diag["edge_density"],
                diag["auto_instances"], "|".join(fail["reasons"]),
            ])
    print(f"Saved {csv_path}")

    # LaTeX table
    print("\nGenerating LaTeX table …")
    table = generate_failure_latex_table(failures)
    tex_path = FAILURE_DIR / "failure_cases.tex"
    tex_path.write_text(table)
    print(f"Saved {tex_path}")

    # Plots
    print("\nGenerating correlation plots …")
    # Use ALL frame results for correlations, not just failures
    all_failures = []
    for row in frame_results:
        diag = extract_frame_diagnostics(proc, row["video"], row["frame_idx"])
        reasons = classify_failure(row, diag)
        all_failures.append({"row": row, "diagnostics": diag, "reasons": reasons})

    generate_failure_correlation_plots(all_failures)
    generate_reason_distribution_plot(all_failures)

    # Failure case images
    if not args.no_images:
        print("\nGenerating failure case images …")
        generate_failure_images(proc, failures[:10])

    print("\nFailure analysis complete. Outputs in results/failure_analysis/")


if __name__ == "__main__":
    main()
