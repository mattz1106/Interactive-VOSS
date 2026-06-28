"""
finetune_microsam.py – Fine-tune MicroSAM on HITL-corrected masks
=================================================================

Uses the accumulated HITL-corrected masks (hitl_data/samples/*/mask_*.png)
paired with their source frames (hitl_data/samples/*/frame.png) to fine-tune
the MicroSAM vit_b_lm checkpoint on domain-specific lifetime-fluorescence data.

After fine-tuning, evaluates the fine-tuned model against ground truth and
compares to the pre-trained baseline.
"""

import os
import sys
import json
import glob
import shutil
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage

# ── paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_ROOT / "hitl_data" / "samples"
GT_DIR = PROJECT_ROOT / "hitl_data" / "ground_truth"
FINETUNE_DIR = PROJECT_ROOT / "results" / "finetune"
CHECKPOINT_DIR = FINETUNE_DIR / "checkpoints"
DATA_DIR = FINETUNE_DIR / "data"
TRAIN_IMAGES = DATA_DIR / "train" / "images"
TRAIN_LABELS = DATA_DIR / "train" / "labels"
VAL_IMAGES = DATA_DIR / "val" / "images"
VAL_LABELS = DATA_DIR / "val" / "labels"


def binary_to_instance_labels(mask: np.ndarray) -> np.ndarray:
    """Convert a binary mask (0/255) to instance-labelled mask (0, 1, 2, ...)."""
    binary = (mask > 127).astype(np.uint8)
    labelled, _ = ndimage.label(binary)
    return labelled.astype(np.int32)


def prepare_data(val_fraction: float = 0.2, min_mask_pixels: int = 10):
    """Prepare train/val splits from HITL samples.

    Pairs each sample's frame.png with a merged instance-labelled mask
    from all mask_*.png files in that sample directory.
    Skips samples with no mask or with masks that are entirely empty.
    """
    for d in [TRAIN_IMAGES, TRAIN_LABELS, VAL_IMAGES, VAL_LABELS]:
        d.mkdir(parents=True, exist_ok=True)

    # Collect all valid (frame, merged_mask) pairs
    pairs = []
    for sample_id in sorted(os.listdir(SAMPLES_DIR)):
        sample_dir = SAMPLES_DIR / sample_id
        frame_path = sample_dir / "frame.png"
        mask_paths = sorted(glob.glob(str(sample_dir / "mask_*.png")))

        if not frame_path.exists() or not mask_paths:
            continue

        # Load and merge all masks for this sample into one instance map
        frame = np.array(Image.open(frame_path))
        instance_map = np.zeros(frame.shape[:2], dtype=np.int32)
        next_id = 1

        for mp in mask_paths:
            binary = np.array(Image.open(mp))
            if binary.max() == 0:
                continue
            # Label connected components in this mask
            labelled, n = ndimage.label(binary > 127)
            for i in range(1, n + 1):
                component = labelled == i
                if component.sum() >= min_mask_pixels:
                    instance_map[component] = next_id
                    next_id += 1

        if instance_map.max() == 0:
            continue  # skip empty

        pairs.append((sample_id, frame_path, instance_map))

    if not pairs:
        print("ERROR: No valid training pairs found.")
        sys.exit(1)

    # Shuffle deterministically and split
    rng = np.random.RandomState(42)
    indices = rng.permutation(len(pairs))
    n_val = max(1, int(len(pairs) * val_fraction))
    val_indices = set(indices[:n_val])

    n_train = n_val_actual = 0
    for idx, (sample_id, frame_path, instance_map) in enumerate(pairs):
        if idx in val_indices:
            img_dir, lbl_dir = VAL_IMAGES, VAL_LABELS
            n_val_actual += 1
        else:
            img_dir, lbl_dir = TRAIN_IMAGES, TRAIN_LABELS
            n_train += 1

        # Save frame as-is (PNG)
        shutil.copy2(frame_path, img_dir / f"{sample_id}.png")

        # Save instance labels as 32-bit TIFF (preserves integer labels)
        from tifffile import imwrite
        imwrite(str(lbl_dir / f"{sample_id}.tif"), instance_map)

    print(f"Prepared {n_train} training + {n_val_actual} validation samples "
          f"(from {len(pairs)} total HITL pairs)")
    return n_train, n_val_actual


def run_finetuning(
    n_epochs: int = 50,
    lr: float = 1e-5,
    freeze_encoder: bool = True,
    batch_size: int = 1,
    patch_shape: tuple = (128, 128),
):
    """Fine-tune MicroSAM vit_b_lm on the prepared HITL data."""
    from micro_sam.training import train_sam, default_sam_loader

    train_image_paths = sorted(glob.glob(str(TRAIN_IMAGES / "*.png")))
    train_label_paths = sorted(glob.glob(str(TRAIN_LABELS / "*.tif")))
    val_image_paths = sorted(glob.glob(str(VAL_IMAGES / "*.png")))
    val_label_paths = sorted(glob.glob(str(VAL_LABELS / "*.tif")))

    print(f"Training images: {len(train_image_paths)}, labels: {len(train_label_paths)}")
    print(f"Validation images: {len(val_image_paths)}, labels: {len(val_label_paths)}")

    assert len(train_image_paths) == len(train_label_paths), "Train image/label count mismatch"
    assert len(val_image_paths) == len(val_label_paths), "Val image/label count mismatch"

    # Build data loaders using MicroSAM's default_sam_loader (handles shuffle attribute)
    train_loader = default_sam_loader(
        raw_paths=train_image_paths,
        raw_key=None,
        label_paths=train_label_paths,
        label_key=None,
        patch_shape=patch_shape,
        with_segmentation_decoder=True,
        is_train=True,
        min_size=10,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = default_sam_loader(
        raw_paths=val_image_paths,
        raw_key=None,
        label_paths=val_label_paths,
        label_key=None,
        patch_shape=patch_shape,
        with_segmentation_decoder=True,
        is_train=False,
        min_size=10,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Freeze image encoder to avoid catastrophic forgetting on small data
    freeze = ["image_encoder"] if freeze_encoder else None

    print(f"\nStarting fine-tuning: {n_epochs} epochs, lr={lr}, "
          f"freeze_encoder={freeze_encoder}, patch={patch_shape}")

    train_sam(
        name="microsam_finetuned_hitl",
        model_type="vit_b_lm",
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=n_epochs,
        early_stopping=10,
        n_objects_per_batch=5,
        with_segmentation_decoder=True,
        freeze=freeze,
        lr=lr,
        save_root=str(CHECKPOINT_DIR),
        verify_n_labels_in_loader=5,
    )

    # Find the best checkpoint (train_sam saves under save_root/checkpoints/name/)
    ckpt_dir = CHECKPOINT_DIR / "checkpoints" / "microsam_finetuned_hitl"
    best_ckpt = ckpt_dir / "best.pt"
    if not best_ckpt.exists():
        # Fall back to latest
        candidates = sorted(ckpt_dir.glob("*.pt"))
        best_ckpt = candidates[-1] if candidates else None

    print(f"\nFine-tuning complete. Best checkpoint: {best_ckpt}")
    return str(best_ckpt) if best_ckpt else None


def evaluate_finetuned(checkpoint_path: str):
    """Evaluate the fine-tuned model against ground truth and compare to baseline.

    Uses point-prompted segmentation (centroid of each GT mask as the click
    prompt), matching the HITL pipeline's actual usage of MicroSAM. Compares
    pre-trained vs fine-tuned IoU on all non-empty GT frames.
    """
    import torch
    from micro_sam.util import get_sam_model

    sys.path.insert(0, str(PROJECT_ROOT))
    from src.evaluation.evaluation import compute_iou

    # Collect GT frames with non-empty masks
    gt_pairs = []
    for video_dir in sorted(GT_DIR.iterdir()):
        if not video_dir.is_dir():
            continue
        index_path = video_dir / "index.jsonl"
        if not index_path.exists():
            continue
        with open(index_path) as f:
            for line in f:
                entry = json.loads(line)
                mask_path = video_dir / Path(entry["mask_path"]).name
                if not mask_path.exists():
                    continue
                gt_mask = np.array(Image.open(mask_path))
                if gt_mask.max() == 0:
                    continue
                gt_pairs.append({
                    "mask": gt_mask,
                    "mask_path": str(mask_path),
                    "video": video_dir.name,
                    "frame_idx": entry.get("frame_idx", 0),
                })

    if not gt_pairs:
        print("No non-empty GT frames found for evaluation.")
        return None

    print(f"\nEvaluating on {len(gt_pairs)} non-empty GT frames (point-prompted)...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {"pretrained": [], "finetuned": []}

    for model_label, ckpt in [("pretrained", None), ("finetuned", checkpoint_path)]:
        print(f"\n  Loading {model_label} model...")

        # get_sam_model returns a SamPredictor by default
        predictor = get_sam_model(
            model_type="vit_b_lm",
            checkpoint_path=ckpt,
            device=device,
        )

        for i, entry in enumerate(gt_pairs):
            gt_mask = entry["mask"]
            video_name = entry["video"]
            frame_idx = entry["frame_idx"]

            frame = _load_frame_for_gt(video_name, frame_idx, gt_mask.shape)
            if frame is None:
                continue

            try:
                # Set image
                predictor.set_image(frame)

                # Use centroid of GT foreground as the click prompt
                gt_binary = (gt_mask > 127).astype(np.uint8)
                ys, xs = np.where(gt_binary > 0)
                centroid_x = int(np.mean(xs))
                centroid_y = int(np.mean(ys))

                point_coords = np.array([[centroid_x, centroid_y]])
                point_labels = np.array([1])  # foreground

                masks, scores, _ = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True,
                )
                # Pick the mask with the highest predicted IoU score
                best_idx = np.argmax(scores)
                pred_binary = masks[best_idx].astype(np.uint8)

                iou = compute_iou(pred_binary, gt_binary)
            except Exception as e:
                print(f"    Error on {video_name} frame {frame_idx}: {e}")
                iou = 0.0

            results[model_label].append({
                "video": video_name,
                "frame_idx": frame_idx,
                "iou": float(iou),
            })

            if (i + 1) % 10 == 0 or i == len(gt_pairs) - 1:
                print(f"    [{model_label}] {i+1}/{len(gt_pairs)} frames processed")

        mean_iou = np.mean([r["iou"] for r in results[model_label]]) if results[model_label] else 0
        print(f"  {model_label}: mean IoU = {mean_iou:.4f} ({len(results[model_label])} frames)")

    # Save results
    results_path = FINETUNE_DIR / "finetune_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Summary
    pre_mean = np.mean([r["iou"] for r in results["pretrained"]]) if results["pretrained"] else 0
    ft_mean = np.mean([r["iou"] for r in results["finetuned"]]) if results["finetuned"] else 0
    delta = ft_mean - pre_mean
    print(f"\n{'='*50}")
    print(f"Pre-trained mean IoU: {pre_mean:.4f}")
    print(f"Fine-tuned  mean IoU: {ft_mean:.4f}")
    print(f"Delta:               {delta:+.4f}")
    print(f"{'='*50}")

    return {"pretrained_iou": pre_mean, "finetuned_iou": ft_mean, "delta": delta}


def _load_frame_for_gt(video_name: str, frame_idx: int, mask_shape: tuple):
    """Try to load the actual video frame matching a GT annotation.

    Attempts to decode the frame directly from the source video.
    """
    import cv2

    # Search for the video file
    videos_dir = PROJECT_ROOT / "videos"
    video_path = None
    for root, dirs, files in os.walk(videos_dir):
        for f in files:
            if f == video_name or f.startswith(video_name.replace(".avi", "").replace(".mp4", "")):
                video_path = os.path.join(root, f)
                break
        if video_path:
            break

    # Also check if video_name itself is a full filename in the GT dir name
    if video_path is None:
        for root, dirs, files in os.walk(videos_dir):
            for f in files:
                if video_name in f or f in video_name:
                    video_path = os.path.join(root, f)
                    break
            if video_path:
                break

    if video_path is None or not os.path.exists(video_path):
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None

    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Resize to match GT mask dimensions if needed
    h, w = mask_shape[:2]
    if frame.shape[:2] != (h, w):
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)

    return frame


def main():
    parser = argparse.ArgumentParser(description="Fine-tune MicroSAM on HITL data")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--no-freeze", action="store_true", help="Don't freeze image encoder")
    parser.add_argument("--prepare-only", action="store_true", help="Only prepare data, don't train")
    parser.add_argument("--eval-only", type=str, default=None, help="Only evaluate a checkpoint")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation after training")
    args = parser.parse_args()

    if args.eval_only:
        evaluate_finetuned(args.eval_only)
        return

    # Step 1: Prepare data
    print("="*50)
    print("Step 1: Preparing training data from HITL samples")
    print("="*50)
    n_train, n_val = prepare_data()

    if args.prepare_only:
        return

    # Step 2: Fine-tune
    print("\n" + "="*50)
    print("Step 2: Fine-tuning MicroSAM")
    print("="*50)
    checkpoint_path = run_finetuning(
        n_epochs=args.epochs,
        lr=args.lr,
        freeze_encoder=not args.no_freeze,
    )

    if not checkpoint_path:
        print("ERROR: Fine-tuning did not produce a checkpoint.")
        sys.exit(1)

    # Step 3: Evaluate
    if not args.skip_eval:
        print("\n" + "="*50)
        print("Step 3: Evaluating fine-tuned vs pre-trained")
        print("="*50)
        evaluate_finetuned(checkpoint_path)


if __name__ == "__main__":
    main()
