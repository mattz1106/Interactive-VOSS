import cv2
import numpy as np
import torch
import os
import micro_sam

from micro_sam.util import get_sam_model          # MicroSAM: download + load model
from micro_sam.instance_segmentation import AutomaticMaskGenerator


class BacteriaAnalyzerMicroSAM:
    def __init__(
        self,
        model_type: str = "vit_b_medical_imaging",  # MicroSAM model tuned for medical imaging
        device: str | None = None,
        points_per_side: int = 32,
        crop_n_layers: int = 1,
        min_mask_region_area: int = 10,
    ):
        """
        Args:
            model_type: MicroSAM model name (e.g. 'vit_b_lm', 'vit_b_medical_imaging', ...).
            device: 'cuda', 'cpu', 'mps', or None (auto). If you want to force GPU: device='cuda'.
            points_per_side: grid density for automatic mask generation.
            crop_n_layers: how many image crops to use; >0 improves small-object detection.
            min_mask_region_area: minimum mask area (in pixels) to keep.
        """
        self.device = device if device is not None else "auto"
        # --- LOAD MICRO SAM MODEL AND PREDICTOR ---
        self.predictor = get_sam_model(
            model_type=model_type,
            device=self.device
        )

        # --- BUILD AUTOMATIC MASK GENERATOR ON TOP OF PREDICTOR ---
        self.mask_generator = AutomaticMaskGenerator(
            predictor=self.predictor,
            points_per_side=points_per_side,
            crop_n_layers=crop_n_layers,
        )

        self.min_mask_region_area = min_mask_region_area

    def analyze_video(self, video_path, frame_interval: int = 10, output_vis: bool = True):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error opening video: {video_path}")
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Analyzing {os.path.basename(video_path)} ({total_frames} frames) with MicroSAM...")

        frame_idx = 0
        processed_count = 0
        counts = []

        # optional: store per-frame info if you want later analysis
        frame_stats = []

        while cap.isOpened():
            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % frame_interval != 0:
                continue

            # --- PREPROCESS: BGR → RGB, uint8 numpy array ---
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # --- GPU WORK: INITIALIZE EMBEDDINGS + AUTOMATIC MASK GENERATION ---
            self.mask_generator.initialize(frame_rgb)

            masks = self.mask_generator.generate(
                pred_iou_thresh=0.86,
                stability_score_thresh=0.92,
                min_mask_region_area=self.min_mask_region_area,
                output_mode="binary_mask",
            )

            # Filter for bacteria-sized objects.
            bacteria_masks = [m for m in masks if m["area"] < 500]
            count = len(bacteria_masks)
            counts.append(count)

            # ---- NEW: compute (x, y) locations for each bacteria ----
            centroids = []
            for m in bacteria_masks:
                seg = m["segmentation"].astype(np.uint8)  # H x W
                M = cv2.moments(seg)
                if M["m00"] != 0:
                    cx = M["m10"] / M["m00"]  # x-coordinate
                    cy = M["m01"] / M["m00"]  # y-coordinate
                    centroids.append((float(cx), float(cy)))

            # Print per-frame summary
            print(f"Frame {frame_idx}: {count} bacteria-sized objects at {centroids}")

            # Save per-frame info (maybe useful later)
            frame_stats.append({
                "frame_idx": frame_idx,
                "count": count,
                "locations": centroids,
            })

            # Save visualization for the first processed frame
            if output_vis and processed_count == 0:
                vis_path = f"vis_microsam_{os.path.basename(video_path)}_{frame_idx}.png"
                self._save_visualization(frame_bgr, bacteria_masks, vis_path)

            processed_count += 1

        cap.release()

        if not counts:
            return None

        avg_count = float(np.mean(counts))
        result = {
            "video": os.path.basename(video_path),
            "average_count": avg_count,
            "min_count": int(np.min(counts)),
            "max_count": int(np.max(counts)),
            "load_classification": self._classify_load(avg_count),
            "frames_analyzed": processed_count,
            "frame_stats": frame_stats,   # per-frame locations
        }
        return result


    @staticmethod
    def _classify_load(count: float) -> str:
        # TODO: calibrate these thresholds
        if count < 50:
            return "Low"
        elif count < 200:
            return "Medium"
        else:
            return "High"

    @staticmethod
    def _save_visualization(image_bgr, masks, filename: str):
        vis_img = image_bgr.copy()
        masks = sorted(masks, key=lambda x: x["area"], reverse=True)

        for mask in masks:
            m = mask["segmentation"]  # H x W boolean numpy array
            color = np.random.randint(0, 255, (3,), dtype=np.uint8)
            vis_img[m] = (0.5 * vis_img[m] + 0.5 * color).astype(np.uint8)

            contours, _ = cv2.findContours(
                m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(vis_img, contours, -1, (0, 255, 0), 1)

        cv2.imwrite(filename, vis_img)
        print(f"Visualization saved to {filename}")


if __name__ == "__main__":
    analyzer = BacteriaAnalyzerMicroSAM(
        model_type="vit_b_medical_imaging",   # or "vit_b_lm" etc.
        device="cuda"                         # FORCE GPU if available
    )

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bac2_dir = os.path.join(base_dir, "bac2")

    if os.path.exists(bac2_dir):
        videos = [f for f in os.listdir(bac2_dir) if f.endswith(".avi")]
        if videos:
            video_path = os.path.join(bac2_dir, videos[0])
            result = analyzer.analyze_video(video_path, frame_interval=10)

            if result is not None:
                print("\n--- MicroSAM Analysis Result ---")
                print(f"Video: {result['video']}")
                print(f"Average Count: {result['average_count']:.2f}")
                print(f"Load: {result['load_classification']}")
            else:
                print("No frames analyzed.")
        else:
            print("No .avi videos found in bac2/")
    else:
        print("bac2/ directory not found")
