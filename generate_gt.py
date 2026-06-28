"""Model-free ground-truth annotation tool.

Presents sampled video frames in an OpenCV window.  The expert draws
ground-truth masks using ONLY manual tools: polygon drawing and brush
painting.  **No segmentation model is used** — this guarantees that
the ground truth is fully independent of MicroSAM / SAM 2 and avoids
the circular-evaluation problem.

Controls (in the OpenCV window)
-------------------------------
  P            – polygon mode (default): click vertices, Enter to close
  B            – brush mode: left-drag to paint, right-drag to erase
  Enter        – close current polygon (polygon mode)
  S            – save current mask as GT for this frame
  E            – save empty mask (no bacteria in this frame)
  R            – reset: clear all annotations on this frame
  U            – undo last polygon
  N            – skip this frame (no GT saved)
  +/-          – increase / decrease brush radius
  Q            – quit annotation

Usage:
    conda activate diss
    python generate_gt.py [--frames-per-video 5]
    python generate_gt.py --output-dir hitl_data/ground_truth_repeat
"""

import argparse
import sys
import os

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path

from src import PROJECT_ROOT

VIDEOS_DIR = PROJECT_ROOT / "videos"
GT_DIR = PROJECT_ROOT / "hitl_data" / "ground_truth"
FRAMES_PER_VIDEO = 5
WINDOW_NAME = "GT Annotation — P=Polygon  B=Brush  Enter=Close  S=Save  E=Empty  R=Reset  Q=Quit"


def _find_videos() -> list[Path]:
    """Recursively find .avi / .mp4 files under VIDEOS_DIR."""
    vids = []
    for ext in ("*.avi", "*.mp4"):
        vids.extend(VIDEOS_DIR.rglob(ext))
    return sorted(vids)


def _extract_frame(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _video_frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def _save_gt(output_dir: Path, video_name: str, frame_idx: int,
             mask: np.ndarray):
    d = output_dir / video_name
    d.mkdir(parents=True, exist_ok=True)
    np.save(str(d / f"frame_{frame_idx:04d}.npy"), mask)


class AnnotationState:
    """Mutable state for the OpenCV annotation window."""

    def __init__(self, frame: np.ndarray):
        self.frame = frame.copy()
        h, w = frame.shape[:2]
        self.mask = np.zeros((h, w), dtype=np.uint8)
        # Polygon mode state
        self.polygon_mode = True
        self.current_polygon: list[tuple[int, int]] = []
        self.polygons: list[list[tuple[int, int]]] = []
        # Brush mode state
        self.brush_radius = 8
        self.drawing = False

    def reset(self):
        h, w = self.frame.shape[:2]
        self.mask = np.zeros((h, w), dtype=np.uint8)
        self.current_polygon.clear()
        self.polygons.clear()

    def close_polygon(self):
        if len(self.current_polygon) >= 3:
            pts = np.array(self.current_polygon, dtype=np.int32)
            cv2.fillPoly(self.mask, [pts], 1)
            self.polygons.append(list(self.current_polygon))
        self.current_polygon.clear()

    def undo_polygon(self):
        if self.polygons:
            self.polygons.pop()
            # Rebuild mask from remaining polygons
            h, w = self.frame.shape[:2]
            self.mask = np.zeros((h, w), dtype=np.uint8)
            for poly in self.polygons:
                pts = np.array(poly, dtype=np.int32)
                cv2.fillPoly(self.mask, [pts], 1)

    def render(self) -> np.ndarray:
        vis = self.frame.copy()
        # Green overlay for mask
        if self.mask.sum() > 0:
            green = np.zeros_like(vis)
            green[:, :, 1] = 180
            m3 = np.stack([self.mask] * 3, axis=-1).astype(bool)
            vis = np.where(m3, cv2.addWeighted(vis, 0.55, green, 0.45, 0),
                           vis)
        # Draw in-progress polygon
        for i, pt in enumerate(self.current_polygon):
            cv2.circle(vis, pt, 4, (0, 255, 255), -1)
            if i > 0:
                cv2.line(vis, self.current_polygon[i - 1], pt,
                         (0, 255, 255), 2)
        # Status bar
        mode = "POLYGON" if self.polygon_mode else f"BRUSH (r={self.brush_radius})"
        area_pct = self.mask.sum() / self.mask.size * 100
        status = f"Mode: {mode} | Mask: {area_pct:.1f}% | Polygons: {len(self.polygons)}"
        cv2.putText(vis, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(vis, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        return cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)


def _mouse_callback(event, x, y, flags, param):
    state: AnnotationState = param
    if state.polygon_mode:
        if event == cv2.EVENT_LBUTTONDOWN:
            state.current_polygon.append((x, y))
    else:
        # Brush mode
        if event == cv2.EVENT_LBUTTONDOWN:
            state.drawing = True
            cv2.circle(state.mask, (x, y), state.brush_radius, 1, -1)
        elif event == cv2.EVENT_MOUSEMOVE and state.drawing:
            cv2.circle(state.mask, (x, y), state.brush_radius, 1, -1)
        elif event == cv2.EVENT_LBUTTONUP:
            state.drawing = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            state.drawing = True
            cv2.circle(state.mask, (x, y), state.brush_radius + 4, 0, -1)
        elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_RBUTTON):
            cv2.circle(state.mask, (x, y), state.brush_radius + 4, 0, -1)
        elif event == cv2.EVENT_RBUTTONUP:
            state.drawing = False


def annotate_frame(
    frame: np.ndarray,
    video_name: str,
    frame_idx: int,
) -> tuple[str, np.ndarray | None]:
    """Interactive annotation loop. Returns ('accept'|'empty'|'skip'|'quit', mask)."""
    state = AnnotationState(frame)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, min(frame.shape[1], 1200),
                     min(frame.shape[0], 900))
    cv2.setMouseCallback(WINDOW_NAME, _mouse_callback, state)

    print(f"    Annotating: {video_name} — frame {frame_idx}")
    print(f"    P=Polygon  B=Brush  Enter=Close  S=Save  "
          f"E=Empty  U=Undo  R=Reset  N=Skip  Q=Quit")

    result = "skip"
    mask = None

    while True:
        cv2.imshow(WINDOW_NAME, state.render())
        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):
            result = "quit"; break
        elif key == ord('n'):
            result = "skip"; break
        elif key == ord('r'):
            state.reset()
            print("    [Reset]")
        elif key == ord('p'):
            state.polygon_mode = True
            print("    [Mode] POLYGON")
        elif key == ord('b'):
            state.polygon_mode = False
            print(f"    [Mode] BRUSH (radius={state.brush_radius})")
        elif key == 13:  # Enter
            state.close_polygon()
        elif key == ord('u'):
            state.undo_polygon()
            print("    [Undo] Removed last polygon")
        elif key == ord('+') or key == ord('='):
            state.brush_radius = min(state.brush_radius + 2, 50)
            print(f"    Brush radius: {state.brush_radius}")
        elif key == ord('-'):
            state.brush_radius = max(state.brush_radius - 2, 2)
            print(f"    Brush radius: {state.brush_radius}")
        elif key == ord('s'):
            if state.current_polygon:
                state.close_polygon()
            if state.mask.sum() > 0:
                mask = state.mask.copy()
                result = "accept"
                break
            else:
                print("    [Save] Nothing drawn yet.")
        elif key == ord('e'):
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            result = "empty"
            break

    return result, mask


def main():
    parser = argparse.ArgumentParser(
        description="Model-free ground truth annotation tool.")
    parser.add_argument("--frames-per-video", type=int,
                        default=FRAMES_PER_VIDEO)
    parser.add_argument("--videos", type=str, default="",
                        help="Comma-separated video indices (default: all).")
    parser.add_argument("--output-dir", type=str, default=str(GT_DIR),
                        help="Output directory for GT masks.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Model-Free Ground Truth Annotation")
    print("  NO segmentation model is used — draw masks manually.")
    print(f"  Output: {output_dir}")
    print("=" * 60)

    videos = _find_videos()
    print(f"\nFound {len(videos)} videos")

    if args.videos:
        indices = [int(x) for x in args.videos.split(",")]
        videos = [videos[i] for i in indices if i < len(videos)]

    for vi, vpath in enumerate(videos):
        vname = vpath.stem
        total = _video_frame_count(vpath)
        print(f"\n[{vi+1}/{len(videos)}] {vname} ({total} frames)")

        # Check existing GT
        existing = list((output_dir / vname).glob("frame_*.npy"))
        if existing:
            print(f"  Already has {len(existing)} GT frames.")

        fpv = args.frames_per_video
        if total <= fpv:
            indices = list(range(total))
        else:
            step = total / (fpv + 1)
            indices = [int(step * (i + 1)) for i in range(fpv)]

        gt_count = 0
        quit_flag = False

        for fi in indices:
            frame = _extract_frame(vpath, fi)
            if frame is None:
                print(f"  [SKIP] Could not read frame {fi}")
                continue

            result, mask = annotate_frame(frame, vname, fi)
            if result == "quit":
                quit_flag = True; break
            elif result == "accept" and mask is not None:
                _save_gt(output_dir, vname, fi, (mask > 0).astype(np.uint8))
                gt_count += 1
                pct = mask.sum() / mask.size * 100
                print(f"    [SAVED] frame {fi} ({pct:.1f}% area)")
            elif result == "empty":
                _save_gt(output_dir, vname, fi,
                         np.zeros(frame.shape[:2], dtype=np.uint8))
                gt_count += 1
                print(f"    [SAVED] Empty GT for frame {fi}")
            else:
                print(f"    [SKIPPED] Frame {fi}")

        print(f"  Saved {gt_count} GT frames")
        if quit_flag:
            break

    cv2.destroyAllWindows()

    # Summary
    all_gt = list(output_dir.rglob("frame_*.npy"))
    vids_with_gt = set(p.parent.name for p in all_gt)
    print(f"\n{'=' * 60}")
    print(f"  Done: {len(all_gt)} GT frames across {len(vids_with_gt)} videos")
    for vn in sorted(vids_with_gt):
        n = len(list((output_dir / vn).glob("frame_*.npy")))
        print(f"    {vn}: {n} frames")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
