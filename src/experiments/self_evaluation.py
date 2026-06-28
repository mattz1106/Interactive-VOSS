"""
self_evaluation.py – Single-Expert Self-Evaluation Protocol
============================================================

Guides a single expert (the developer) through systematic evaluation
sessions that generate the quantitative data needed for the
dissertation, without requiring additional participants.

Generates data for:
  B13: Whisper Domain-Term WER (live recording)
  B14: Intra-Rater Reliability (repeated segmentation)

All data is saved to results/self_evaluation/ as JSON and CSV.

Usage
-----
  python self_evaluation.py [--benchmark 13,14]
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.evaluation.evaluation import (
    compute_iou,
    compute_dice,
    compute_jf,
    compute_wer,
    compute_wer_batch,
    intra_rater_from_repeated_runs,
    bootstrap_ci,
)
from src.core.processor import (
    AIProcessor,
    VoiceTranscriber,
    classify_video,
    VIDEOS_DIR,
)
from src import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results" / "self_evaluation"


# ===================================================================
# B13: Whisper Domain-Term WER
# ===================================================================

# Known domain sentences that the expert will record and Whisper will
# transcribe.  WER is computed against these references.
DOMAIN_WER_SENTENCES = [
    "stained E. coli bacteria in the upper left region",
    "there are rod-shaped bacillus cells in the center",
    "the bright cluster is autofluorescence not real bacteria",
    "unstained control sample with background noise",
    "I can see a colony of staphylococcus near the membrane",
    "faint highlighted bacteria dividing in the lower right",
    "this is debris not a cell ignore it",
    "small dim round cells scattered across the frame",
    "the fluorescent signal is stronger on the left side",
    "elongated organism moving through the field of view",
    "nucleus visible inside the large cell structure",
    "artefact from staining process on the right edge",
    "dense cluster of E. coli mixed with cell debris",
    "I think that bright spot might be autofluorescence",
    "definitely stained bacteria here very faint signal",
]


def run_wer_benchmark_live(proc: AIProcessor) -> Dict[str, Any]:
    """Record audio for each domain sentence and compute real WER.

    This requires a microphone. The expert reads each sentence aloud,
    Whisper transcribes it, and WER is computed.
    """
    print("\n" + "=" * 60)
    print(" B13: Whisper Domain-Term WER (live recording)")
    print("=" * 60)
    print(" You will be asked to read domain sentences aloud.")
    print(" Whisper will transcribe each, and WER will be computed.")
    print("=" * 60)

    if not proc.voice._ensure_loaded():
        print("  ERROR: Whisper not available. Record .wav files first.")
        return {"error": "whisper_unavailable"}

    pairs = []
    for i, sentence in enumerate(DOMAIN_WER_SENTENCES):
        print(f"\n  [{i+1}/{len(DOMAIN_WER_SENTENCES)}] Read aloud:")
        print(f"  >>> {sentence}")
        audio_path = input("  Enter path to recorded .wav file (or 'skip'): ").strip()
        if audio_path.lower() == "skip":
            continue
        text, status = proc.voice.transcribe(audio_path)
        if text:
            pairs.append((sentence, text))
            wer = compute_wer(sentence, text)
            print(f"  Whisper: \"{text}\"")
            print(f"  WER: {wer['wer']:.1%} (S={wer['substitutions']} D={wer['deletions']} I={wer['insertions']})")
        else:
            print(f"  Failed: {status}")

    if not pairs:
        print("  No recordings provided. Cannot compute WER.")
        return {"error": "no_recordings"}

    wer_results = compute_wer_batch(pairs)
    print(f"\n  Overall WER: {wer_results['aggregate_wer']:.1%} over {len(pairs)} sentences")
    return {"wer": wer_results, "mode": "live"}


# ===================================================================
# B14: Intra-Rater Reliability (real repeated annotations)
# ===================================================================

GT_DIR = PROJECT_ROOT / "hitl_data" / "ground_truth"
GT_REPEAT_DIR = PROJECT_ROOT / "hitl_data" / "ground_truth_repeat"


def _load_gt_dir(base: Path) -> Dict[str, Dict[int, np.ndarray]]:
    """Load all GT masks from a directory tree.

    Supports two formats:
      - .npy files:  <base>/<video>/frame_XXXX.npy
      - legacy:      <base>/<video>/index.jsonl  +  PNG masks
    Returns {video_name: {frame_idx: mask_array}}.
    """
    result: Dict[str, Dict[int, np.ndarray]] = {}
    if not base.exists():
        return result
    for video_dir in sorted(base.iterdir()):
        if not video_dir.is_dir():
            continue
        masks: Dict[int, np.ndarray] = {}
        # Try .npy first
        npy_files = sorted(video_dir.glob("frame_*.npy"))
        if npy_files:
            for npy in npy_files:
                fidx = int(npy.stem.split("_")[1])
                masks[fidx] = np.load(npy)
        else:
            # Legacy JSONL format
            jsonl = video_dir / "index.jsonl"
            if jsonl.exists():
                for line in jsonl.read_text().splitlines():
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    fidx = entry["frame_index"]
                    mask_path = video_dir / entry["mask_file"]
                    if mask_path.exists():
                        m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                        masks[fidx] = (m > 127).astype(np.uint8)
        if masks:
            result[video_dir.name] = masks
    return result


def run_intra_rater_benchmark() -> Dict[str, Any]:
    """Measure intra-rater reliability from two independent GT sessions.

    Compares masks in ``hitl_data/ground_truth/`` (session 1) against
    ``hitl_data/ground_truth_repeat/`` (session 2), both created with
    the model-free annotation tool (generate_gt.py).

    Only frames present in BOTH sessions are compared.
    """
    print("\n" + "=" * 60)
    print(" B14: Intra-Rater Reliability (real repeated annotations)")
    print("=" * 60)

    gt1 = _load_gt_dir(GT_DIR)
    gt2 = _load_gt_dir(GT_REPEAT_DIR)

    if not gt1:
        print(f"  ERROR: No GT found in {GT_DIR}")
        return {"error": f"no_gt_in_{GT_DIR}"}
    if not gt2:
        print(f"  ERROR: No repeat GT found in {GT_REPEAT_DIR}")
        print(f"  Run: python generate_gt.py --output-dir hitl_data/ground_truth_repeat")
        return {"error": f"no_gt_in_{GT_REPEAT_DIR}"}

    common_videos = sorted(set(gt1) & set(gt2))
    if not common_videos:
        print("  ERROR: No overlapping videos between GT sessions.")
        return {"error": "no_common_videos"}

    per_frame_iou: List[float] = []
    per_frame_dice: List[float] = []
    per_video: Dict[str, Dict[str, Any]] = {}

    for vname in common_videos:
        common_frames = sorted(set(gt1[vname]) & set(gt2[vname]))
        if not common_frames:
            continue
        v_ious: List[float] = []
        v_dices: List[float] = []
        for fidx in common_frames:
            m1 = gt1[vname][fidx]
            m2 = gt2[vname][fidx]
            # Resize if shapes differ (shouldn't normally happen)
            if m1.shape != m2.shape:
                m2 = cv2.resize(m2, (m1.shape[1], m1.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
            iou = compute_iou(m1, m2)
            dice = compute_dice(m1, m2)
            v_ious.append(iou)
            v_dices.append(dice)
            per_frame_iou.append(iou)
            per_frame_dice.append(dice)

        per_video[vname] = {
            "mean_iou": float(np.mean(v_ious)),
            "mean_dice": float(np.mean(v_dices)),
            "n_frames": len(common_frames),
        }
        print(f"  {vname}: IoU={np.mean(v_ious):.3f}  "
              f"Dice={np.mean(v_dices):.3f}  ({len(common_frames)} frames)")

    overall_iou = float(np.mean(per_frame_iou)) if per_frame_iou else 0.0
    overall_dice = float(np.mean(per_frame_dice)) if per_frame_dice else 0.0
    iou_ci = bootstrap_ci(per_frame_iou) if len(per_frame_iou) >= 5 else None

    print(f"\n  Overall mean IoU: {overall_iou:.3f}")
    print(f"  Overall mean Dice: {overall_dice:.3f}")
    if iou_ci:
        print(f"  95% CI (IoU): [{iou_ci['ci_lower']:.3f}, {iou_ci['ci_upper']:.3f}]")
    print(f"  Total frames compared: {len(per_frame_iou)}")

    return {
        "overall_mean_iou": overall_iou,
        "overall_mean_dice": overall_dice,
        "iou_ci": iou_ci,
        "n_frames": len(per_frame_iou),
        "n_videos": len(per_video),
        "per_video": per_video,
    }


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Single-expert self-evaluation protocol.",
    )
    parser.add_argument(
        "--benchmarks", type=str, default="13,14",
        help="Comma-separated benchmark numbers (13=WER, 14=intra-rater).",
    )
    args = parser.parse_args()

    benchmarks = set(int(x) for x in args.benchmarks.split(","))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" Single-Expert Self-Evaluation Protocol")
    print("=" * 60)
    print(f" Benchmarks: {sorted(benchmarks)}")
    print("=" * 60)

    proc = AIProcessor()
    results: Dict[str, Any] = {"metadata": {"benchmarks": sorted(benchmarks)}}
    t0 = time.time()

    if 13 in benchmarks:
        results["wer"] = run_wer_benchmark_live(proc)

    if 14 in benchmarks:
        results["intra_rater"] = run_intra_rater_benchmark()

    elapsed = time.time() - t0
    results["metadata"]["elapsed_s"] = round(elapsed, 1)

    # Save
    out_path = RESULTS_DIR / "self_evaluation_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {out_path}")

    # Summary
    print("\n" + "=" * 60)
    print(" SUMMARY")
    print("=" * 60)
    if "wer" in results and "wer" in results["wer"]:
        wer_data = results["wer"]["wer"]
        print(f"  WER (domain terms): {wer_data.get('aggregate_wer', 'N/A')}")
    if "intra_rater" in results:
        ir = results["intra_rater"]
        print(f"  Intra-rater IoU: {ir.get('overall_mean_iou', 'N/A')}")
    print(f"\n  Done in {elapsed:.0f}s.")

    proc.cleanup()


if __name__ == "__main__":
    main()
