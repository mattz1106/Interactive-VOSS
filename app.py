"""  
Voice-Guided Video Segmentation - Data Collection Interface

Two tabs:
  Segmentation - voice/text guided segmentation with accept/reject
  Ground Truth  - auto-detect → brush refine → save (no voice, keeps GT independent)
"""

from pathlib import Path
import json as _json
import re
import tempfile
import time as _time
from datetime import datetime as _dt

import cv2
import gradio as gr
import numpy as np
from scipy import ndimage

from src.core.processor import (
    AIProcessor, apply_mask_correction, classify_video,
    create_overlay, get_video_guidance,
    parse_voice_correction, VoiceTranscriber,
)

processor = AIProcessor()

SESSIONS_DIR = Path("hitl_data/sessions")
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def _save_session(video_name: str, frame_idx: int, mode: str,
                  clicks: list | None = None,
                  transcription: str = "",
                  extracted_prompts: list | None = None,
                  llm_action: str = ""):
    """Save a HITL interaction session for experiment replay."""
    ts = _dt.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(video_name).stem if video_name else "unknown"
    fname = f"{stem}_f{frame_idx}_{mode}_{ts}.json"
    record = {
        "video_name": stem,
        "frame_idx": int(frame_idx),
        "mode": mode,
        "clicks": clicks or [],
        "transcription": transcription,
        "extracted_prompts": extracted_prompts or [],
        "llm_action": llm_action,
        "timestamp": _time.time(),
    }
    with open(SESSIONS_DIR / fname, "w") as f:
        _json.dump(record, f, indent=2)


# ── Helpers ───────────────────────────────────────────────────────

_mp4_cache: dict[str, str] = {}


def _to_mp4(avi_path: str) -> str:
    """Convert an AVI to a browser-friendly mp4, cached."""
    if avi_path.lower().endswith(".mp4"):
        return avi_path
    if avi_path in _mp4_cache:
        cached = _mp4_cache[avi_path]
        if Path(cached).exists():
            return cached
    cap = cv2.VideoCapture(avi_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    writer = cv2.VideoWriter(tmp.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    writer.release()
    cap.release()
    _mp4_cache[avi_path] = tmp.name
    return tmp.name

def _video_path(name: str) -> str:
    return processor.get_video_path(name)


def _short_name(full: str) -> str:
    """Turn the long AVI filenames into readable short labels."""
    vtype = classify_video(full)
    tag = {"ecoli": "E.coli", "control": "Control", "external": "Ext"}.get(vtype, "Unknown")
    m = re.search(r"_(\d{2}_\d{2}_\d{2})_\d{8}", full)
    ts = m.group(1).replace("_", ":") if m else ""
    sample = ""
    sm = re.search(r"_(B2[ABab]|23C)_", full)
    if sm:
        sample = sm.group(1).upper()
    # For external videos, just use the filename stem
    if vtype == "external" and not ts:
        stem = Path(full).stem
        return f"{tag} — {stem}"
    return f"{tag} {sample} {ts}".strip()


def _build_video_choices():
    raw = processor.get_video_list()
    return [(f"{_short_name(r)}", r) for r in raw]


def _grab(video_name, frame_idx):
    if not video_name:
        return None
    return processor.extract_frame(_video_path(video_name), int(frame_idx))


def _merge_masks(masks):
    if not masks:
        return None
    merged = masks[0].copy()
    for m in masks[1:]:
        merged = np.maximum(merged, m)
    return merged


def _overlay_from_masks(frame, masks):
    if not masks:
        return frame
    # Ensure all masks are 2D (brush editor may produce 3D/RGBA arrays)
    clean = []
    for m in masks:
        if m.ndim == 3:
            m = m[:, :, 0]
        clean.append((m > 0).astype(np.uint8))
    boxes = processor._masks_to_boxes(clean)
    return create_overlay(frame, clean, boxes)


def _auto_grab_seg(video_name, frame_idx):
    frame_idx = int(frame_idx)
    if not video_name:
        return frame_idx, None
    return frame_idx, processor.extract_frame(_video_path(video_name), frame_idx)


def _auto_grab_gt(video_name, frame_idx):
    frame_idx = int(frame_idx)
    if not video_name:
        return frame_idx, None, None, None, None, ""
    frame = processor.extract_frame(_video_path(video_name), frame_idx)
    if frame is None:
        return frame_idx, None, None, None, None, ""
    gt_masks = processor.hitl.load_ground_truth(Path(video_name).name)
    note = f"Frame {frame_idx}"
    if frame_idx in gt_masks:
        note += " — GT exists (will overwrite)"
    editor_val = {"background": frame, "layers": [], "composite": frame}
    return frame_idx, frame, editor_val, None, None, note


# ── Segmentation Handlers ────────────────────────────────────────

def seg_on_video(video_name):
    if not video_name:
        return "", None, None, 0, gr.update(maximum=0, value=0), ""
    vp = _video_path(video_name)
    info = processor.get_video_info(vp)
    total = info.get("total_frames", 0)
    guidance = get_video_guidance(video_name)
    info_text = (
        f"**{guidance['label']}** — "
        f"{total} frames, {info.get('width',0)}×{info.get('height',0)}"
    )
    frame = processor.extract_frame(vp, 0)
    mp4 = _to_mp4(vp)
    return (info_text, frame, mp4, 0,
            gr.update(maximum=max(total - 1, 0), value=0),
            guidance["speak_prompt"])


def seg_collect_click(click_points, video_name, frame_idx, evt: gr.SelectData):
    """Accumulate click-points on the frame image for click-mode segmentation."""
    if not video_name:
        return click_points, None, "Select a video first."
    x, y = evt.index[0], evt.index[1]
    if click_points is None:
        click_points = []
    click_points = click_points + [{"x": x, "y": y, "label": 1, "t": _time.time()}]
    # Draw collected points on frame for visual feedback
    frame = processor.extract_frame(_video_path(video_name), int(frame_idx))
    if frame is not None:
        vis = frame.copy()
        for pt in click_points:
            cv2.circle(vis, (pt["x"], pt["y"]), 6, (0, 255, 0), -1)
            cv2.circle(vis, (pt["x"], pt["y"]), 7, (255, 255, 255), 2)
        return click_points, vis, f"{len(click_points)} point(s) placed. Click more or press 'Segment by Click'."
    return click_points, None, f"{len(click_points)} point(s) placed."


def seg_clear_clicks():
    """Reset accumulated click points."""
    return [], "Clicks cleared."


def seg_voice_collect_click(click_points, video_name, frame_idx, evt: gr.SelectData):
    """Accumulate click-points on the voice-mode frame image."""
    if not video_name:
        return click_points, None, "Select a video first."
    x, y = evt.index[0], evt.index[1]
    if click_points is None:
        click_points = []
    click_points = click_points + [{"x": x, "y": y, "label": 1, "t": _time.time()}]
    frame = processor.extract_frame(_video_path(video_name), int(frame_idx))
    if frame is not None:
        vis = frame.copy()
        for pt in click_points:
            cv2.circle(vis, (pt["x"], pt["y"]), 6, (0, 255, 0), -1)
            cv2.circle(vis, (pt["x"], pt["y"]), 7, (255, 255, 255), 2)
        return click_points, vis, f"{len(click_points)} point(s) placed. Record voice + click 'Segment by Voice'."
    return click_points, None, f"{len(click_points)} point(s) placed."


def seg_voice_clear_clicks(video_name, frame_idx):
    """Reset voice-mode click points and restore clean frame."""
    frame = None
    if video_name:
        frame = processor.extract_frame(_video_path(video_name), int(frame_idx))
    return [], frame, "Clicks cleared."


def seg_click_segment(click_points, video_name, frame_idx):
    """Run MicroSAM point-prompted segmentation from accumulated clicks (no voice)."""
    if not video_name:
        return None, None, "", "", [], "Select a video first."
    if not click_points:
        return None, None, "", "", [], "Click on the frame image to place points first."

    vp = _video_path(video_name)
    frame_idx = int(frame_idx)
    frame = processor.extract_frame(vp, frame_idx)
    if frame is None:
        return None, None, "", "", [], "Could not extract frame."

    points = [[pt["x"], pt["y"]] for pt in click_points]
    labels = [pt.get("label", 1) for pt in click_points]

    masks = processor.segmenter.segment_with_points(frame, points, labels)
    if not masks:
        return None, frame, "", "MicroSAM returned no mask for these points.", click_points, ""

    boxes = processor._masks_to_boxes(masks)
    ref_overlay = create_overlay(frame, masks, boxes)

    # SAM 2 propagation
    info = processor.get_video_info(vp)
    fps = info.get("fps", 30)
    vid_out_path = None
    if processor.sam2_video.available and masks:
        frame_dir, n_frames = processor._extract_video_frames(vp)
        video_segments = {}
        if n_frames > 0:
            video_segments = processor.sam2_video.propagate_masks(
                frame_dir, frame_idx, ref_masks=masks,
            )
            if video_segments:
                from src import PROJECT_ROOT
                out_file = str(
                    PROJECT_ROOT / "hitl_data" / "video_outputs"
                    / f"click_{int(_time.time())}.mp4"
                )
                Path(out_file).parent.mkdir(parents=True, exist_ok=True)
                vid_out_path = processor._create_output_video(
                    frame_dir, video_segments, out_file, fps,
                )
        propagation = (
            f"SAM 2 propagation: {len(video_segments)} frames"
            if video_segments else "SAM 2 propagation failed"
        )
    else:
        propagation = "SAM 2 not available — single-frame only"

    vtype = classify_video(vp)
    sid = processor.hitl.create_sample(
        vp, frame_idx, frame, "", [],
        boxes, [1.0] * len(masks), masks, mode="click_only",
    )

    # Save session for experiment replay
    _save_session(video_name, frame_idx, "click",
                  clicks=click_points)

    info_text = (
        f"Sample type: {vtype}\n"
        f"Mode: Click-only (no voice)\n"
        f"Points: {len(points)}\n"
        f"Masks: {len(masks)}\n"
        f"Video: {propagation}\n"
        f"Sample: {sid}"
    )
    return vid_out_path, ref_overlay, info_text, sid, [], ""


def seg_voice(video_name, frame_idx, audio, voice_click_points):
    if not video_name:
        return None, None, "Select a video first.", ""
    if audio is None:
        return None, None, "Record your voice first.", ""

    # Convert accumulated click points to arrays for process_video_voice_guided
    points_arg, labels_arg = None, None
    if voice_click_points:
        points_arg = [[pt["x"], pt["y"]] for pt in voice_click_points]
        labels_arg = [pt.get("label", 1) for pt in voice_click_points]

    vid, overlay, text, info, sid = processor.process_video_voice_guided(
        _video_path(video_name), int(frame_idx), audio,
        points_arg, labels_arg,
    )
    prompts_list = []
    if sid:
        sample = processor.hitl.get_sample(sid)
        prompts_list = (sample or {}).get("text_prompts", [])
    # Record session for experiment replay — include clicks if present
    mode_label = "voice_and_click" if voice_click_points else "voice"
    _save_session(video_name, int(frame_idx), mode_label,
                  clicks=voice_click_points or [],
                  transcription=text or "",
                  extracted_prompts=prompts_list)
    status = f"Voice: \"{text}\" — {info}" if text else "Segmentation complete."
    if voice_click_points:
        status += f"\n+ {len(voice_click_points)} click point(s) used."
    # If LLM decided nothing to segment, mark session as complete
    if not sid and "no targets" in (info or "").lower():
        status += " ✓ Session saved — no Accept needed."
    return vid, overlay, status, sid


def seg_accept(sample_id):
    if not sample_id:
        return "No sample to accept (session already saved)."
    ok = processor.hitl.accept_sample(sample_id, "")
    return "Saved." if ok else "Failed."


def seg_reject(sample_id):
    if not sample_id:
        return "Run a segmentation first."
    ok = processor.hitl.reject_sample(sample_id, "")
    return "Rejected." if ok else "Failed."


# ── Ground Truth Handlers ────────────────────────────────────────

def gt_on_video(video_name):
    if not video_name:
        return ("", 0, gr.update(maximum=0, value=0), None, None,
                None, None, None, _gt_status_text())
    vp = _video_path(video_name)
    info = processor.get_video_info(vp)
    total = info.get("total_frames", 0)
    vtype = classify_video(video_name)
    tag = {"ecoli": "E.coli", "control": "Control"}.get(vtype, "")
    info_text = f"**{tag}** — {total} frames, {info.get('width',0)}×{info.get('height',0)}"
    slider_max = max(total - 1, 0)
    frame = processor.extract_frame(vp, 0)
    mp4 = _to_mp4(vp)
    editor_val = {"background": frame, "layers": [], "composite": frame}
    return (info_text, 0, gr.update(maximum=slider_max, value=0),
            frame, mp4, editor_val, None, None, _gt_status_text())


def gt_auto(video_name, frame_idx):
    """Auto-detect (no voice) → show all candidates, unfiltered."""
    if not video_name:
        return None, None, None, "Select a video."
    frame_idx = int(frame_idx)
    frame = processor.extract_frame(_video_path(video_name), frame_idx)
    if frame is None:
        return None, None, None, "Could not read frame."

    masks, _ = processor.segmenter.auto_segment(frame)
    if not masks:
        return frame, None, None, "Auto-detect found nothing. Use brush to paint the mask manually, or Save Empty if no bacteria."

    overlay = _overlay_from_masks(frame, masks)
    merged = _merge_masks(masks)
    editor_val = {"background": overlay, "layers": [], "composite": overlay}
    return (overlay, editor_val, merged,
            f"Auto-detected {len(masks)} structures (unfiltered). "
            f"Use brush to refine, then Save.")


def gt_refine_from_brush(video_name, frame_idx, editor_value, existing_mask):
    """Refine mask using brush strokes as point prompts for MicroSAM.

    Green strokes → foreground points, red strokes → background points.
    MicroSAM segments precisely from these points (not bounding boxes).
    """
    if not video_name:
        return None, None, None, "Select a video."
    frame_idx = int(frame_idx)
    frame = processor.extract_frame(_video_path(video_name), frame_idx)
    if frame is None:
        return None, None, None, "Could not read frame."

    fg_points, bg_points = _points_from_brush(editor_value)

    if not fg_points and not bg_points:
        return None, None, existing_mask, (
            "No brush strokes found. Paint **green** on targets, "
            "**red** on background, then click Refine."
        )

    # Combine into point prompts for MicroSAM
    points = fg_points + bg_points
    labels = [1] * len(fg_points) + [0] * len(bg_points)

    masks = processor.segmenter.segment_with_points(frame, points, labels)

    if not masks:
        return None, None, existing_mask, "MicroSAM could not segment from those points. Try different placements."

    result_mask = _merge_masks(masks)

    # Merge with existing mask if present
    if existing_mask is not None:
        result_mask = np.maximum(result_mask, existing_mask)

    masks_list = [result_mask] if result_mask.sum() > 0 else []
    overlay = _overlay_from_masks(frame, masks_list) if masks_list else frame
    editor_val = {"background": overlay, "layers": [], "composite": overlay}

    return (overlay, editor_val, result_mask,
            f"Segmented from {len(fg_points)} foreground + {len(bg_points)} "
            f"background points. Review and Save, or refine more.")


def gt_direct_brush(video_name, frame_idx, editor_value, existing_mask):
    """Use brush strokes directly as the mask — no MicroSAM.

    Green strokes become the mask exactly as painted (pixel-perfect).
    Red strokes erase from the existing mask.
    Good for large structures where you want full manual control.
    """
    if not video_name:
        return None, None, None, "Select a video."
    frame_idx = int(frame_idx)
    frame = processor.extract_frame(_video_path(video_name), frame_idx)
    if frame is None:
        return None, None, None, "Could not read frame."

    add_mask, remove_mask = _raw_masks_from_brush(editor_value)

    if add_mask is None and remove_mask is None:
        return None, None, existing_mask, (
            "No brush strokes found. Paint **green** for target regions, "
            "**red** to erase. Click 'Use brush as mask'."
        )

    if existing_mask is not None:
        result_mask = existing_mask.copy()
    else:
        result_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    msgs = []
    if add_mask is not None:
        result_mask = np.maximum(result_mask, add_mask)
        msgs.append("Added painted region")
    if remove_mask is not None:
        result_mask = result_mask * (1 - remove_mask)
        msgs.append("Erased painted region")

    masks_list = [result_mask] if result_mask.sum() > 0 else []
    overlay = _overlay_from_masks(frame, masks_list) if masks_list else frame
    editor_val = {"background": overlay, "layers": [], "composite": overlay}

    return overlay, editor_val, result_mask, " + ".join(msgs) + ". Review and Save, or paint more."


def _points_from_brush(editor_value, max_points_per_region=3):
    """Extract foreground/background point prompts from brush strokes.

    Returns (fg_points, bg_points) as lists of [x, y].
    Samples points along the stroke centerline instead of just the bbox center.
    """
    if editor_value is None:
        return [], []
    layers = editor_value.get("layers", [])
    if not layers:
        return [], []

    green_mask = None
    red_mask = None

    for layer in layers:
        if layer is None:
            continue
        arr = np.asarray(layer)
        if arr.ndim != 3 or arr.shape[2] < 3:
            continue
        if arr.shape[2] == 4:
            visible = arr[:, :, 3] > 0
        else:
            visible = np.any(arr > 0, axis=2)
        if not np.any(visible):
            continue

        r = arr[:, :, 0].astype(float)
        g = arr[:, :, 1].astype(float)
        gp = visible & (g > r + 30)
        rp = visible & (r > g + 30)
        # Default: treat ambiguous brush as foreground
        if not np.any(gp) and not np.any(rp) and np.any(visible):
            gp = visible

        if np.any(gp):
            gm = gp.astype(np.uint8)
            green_mask = gm if green_mask is None else np.maximum(green_mask, gm)
        if np.any(rp):
            rm = rp.astype(np.uint8)
            red_mask = rm if red_mask is None else np.maximum(red_mask, rm)

    def _sample_points(mask_2d, max_per=max_points_per_region, min_area=10):
        if mask_2d is None or mask_2d.sum() == 0:
            return []
        labelled, n = ndimage.label(mask_2d)
        pts = []
        for i in range(1, n + 1):
            ys, xs = np.where(labelled == i)
            if len(ys) < min_area:
                continue
            # Sample up to max_per points spread along the region
            indices = np.linspace(0, len(ys) - 1, min(max_per, len(ys)), dtype=int)
            for idx in indices:
                pts.append([int(xs[idx]), int(ys[idx])])
        return pts

    fg = _sample_points(green_mask)
    bg = _sample_points(red_mask)
    return fg, bg


def _raw_masks_from_brush(editor_value):
    """Extract raw pixel masks from brush strokes (no MicroSAM).

    Returns (add_mask, remove_mask) as uint8 arrays or None.
    """
    if editor_value is None:
        return None, None
    layers = editor_value.get("layers", [])
    if not layers:
        return None, None

    add_mask = None
    remove_mask = None

    for layer in layers:
        if layer is None:
            continue
        arr = np.asarray(layer)
        if arr.ndim != 3 or arr.shape[2] < 3:
            continue
        if arr.shape[2] == 4:
            visible = arr[:, :, 3] > 0
        else:
            visible = np.any(arr > 0, axis=2)
        if not np.any(visible):
            continue

        r = arr[:, :, 0].astype(float)
        g = arr[:, :, 1].astype(float)
        gp = visible & (g > r + 30)
        rp = visible & (r > g + 30)
        if not np.any(gp) and not np.any(rp) and np.any(visible):
            gp = visible

        if np.any(gp):
            gm = gp.astype(np.uint8)
            add_mask = gm if add_mask is None else np.maximum(add_mask, gm)
        if np.any(rp):
            rm = rp.astype(np.uint8)
            remove_mask = rm if remove_mask is None else np.maximum(remove_mask, rm)

    return add_mask, remove_mask


def gt_save(video_name, frame_idx, gt_mask):
    if not video_name:
        return "Select a video.", _gt_status_text()
    if gt_mask is None:
        return "No mask yet — run auto-detect or segment first.", _gt_status_text()
    frame_idx = int(frame_idx)
    vname = Path(video_name).name
    # Ensure mask is 2D binary (brush editor may produce 3D/RGBA)
    mask = np.asarray(gt_mask)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = (mask > 0).astype(np.uint8)
    processor.hitl.save_ground_truth(vname, frame_idx, mask)
    total = sum(processor.hitl.get_ground_truth_summary().values())
    return f"Saved frame {frame_idx}. Total GT: {total} frames.", _gt_status_text()


def gt_save_empty(video_name, frame_idx):
    """Save an empty (all-zero) GT mask — for frames with no bacteria."""
    if not video_name:
        return "Select a video.", _gt_status_text()
    frame_idx = int(frame_idx)
    frame = processor.extract_frame(_video_path(video_name), frame_idx)
    if frame is None:
        return "Could not read frame.", _gt_status_text()
    vname = Path(video_name).name
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    processor.hitl.save_ground_truth(vname, frame_idx, mask)
    total = sum(processor.hitl.get_ground_truth_summary().values())
    return f"Saved EMPTY GT for frame {frame_idx}. Total GT: {total} frames.", _gt_status_text()


def _gt_status_text():
    summary = processor.hitl.get_ground_truth_summary()
    if not summary:
        return "No ground truth yet."
    lines = []
    total = 0
    for vname, count in summary.items():
        lines.append(f"• {vname}: {count}")
        total += count
    lines.append(f"**Total: {total} frames**")
    if total < 50:
        lines.append("_Target: ≥50 frames across all videos._")
    return "\n".join(lines)


# ── UI ────────────────────────────────────────────────────────────

def build_ui():
    choices = _build_video_choices()

    with gr.Blocks(
        title="Voice-Guided Video Segmentation",
    ) as demo:

        gr.Markdown("# Voice-Guided Video Segmentation — Data Collection")

        with gr.Tabs():
            # ════════════════════════════════════════════════════
            # TAB 1: SEGMENTATION
            # ════════════════════════════════════════════════════
            with gr.TabItem("Segmentation"):
                sample_id = gr.State("")

                with gr.Row():
                    with gr.Column(scale=1):
                        seg_video_dd = gr.Dropdown(choices=choices, label="Video", interactive=True)
                        seg_info = gr.Markdown("")
                        seg_frame_slider = gr.Slider(label="Frame", minimum=0, maximum=0, step=1, value=0)
                        seg_frame_num = gr.Number(label="Frame #", value=0, precision=0, minimum=0)
                    with gr.Column(scale=1):
                        seg_frame_img = gr.Image(
                            label="Current frame", type="numpy", height=300, interactive=False,
                        )
                    with gr.Column(scale=1):
                        seg_video_player = gr.Video(label="Video preview", height=300)

                gr.Markdown("---")
                with gr.Tabs() as seg_mode_tabs:
                    with gr.TabItem("Click Mode"):
                        seg_click_points = gr.State([])
                        gr.Markdown(
                            "Click on the image to place point prompts on bacteria, "
                            "then press *Segment by Click*."
                        )
                        with gr.Row():
                            seg_click_img = gr.Image(
                                label="Click to place points → Result", type="numpy", height=600,
                            )
                            seg_click_video_out = gr.Video(label="Tracked video", height=400)
                        seg_click_status = gr.Textbox(interactive=False, show_label=False, value="Click on the image to place points.")
                        with gr.Row():
                            seg_click_btn = gr.Button("Segment by Click", variant="primary")
                            seg_clear_btn = gr.Button("Clear points", variant="secondary")
                        with gr.Row():
                            seg_click_accept_btn = gr.Button("Accept", variant="primary")
                            seg_click_reject_btn = gr.Button("Reject", variant="stop")

                    with gr.TabItem("Voice Mode"):
                        seg_voice_click_points = gr.State([])
                        gr.Markdown(
                            "**Concurrent voice + click:** Place clicks on bacteria below, "
                            "then record your voice description, then press *Segment by Voice*. "
                            "Clicks are optional — voice-only still works."
                        )
                        with gr.Row():
                            with gr.Column():
                                seg_voice_click_img = gr.Image(
                                    label="Click to place points (optional)", type="numpy", height=400,
                                )
                                seg_voice_click_status = gr.Textbox(
                                    interactive=False, show_label=False,
                                    value="Click on bacteria, then record voice below.",
                                )
                                seg_voice_clear_btn = gr.Button("Clear points", variant="secondary")
                            with gr.Column():
                                seg_speak_hint = gr.Textbox(label="Example prompt", interactive=False, lines=1)
                                seg_audio = gr.Audio(sources=["microphone"], type="numpy", label="Record")
                                seg_voice_btn = gr.Button("Segment by Voice", variant="primary")
                        with gr.Row():
                            seg_voice_overlay = gr.Image(label="Result", type="numpy", height=400, interactive=False)
                            seg_voice_video_out = gr.Video(label="Tracked video", height=400)
                        seg_voice_status = gr.Textbox(interactive=False, show_label=False)
                        with gr.Row():
                            seg_voice_accept_btn = gr.Button("Accept", variant="primary")
                            seg_voice_reject_btn = gr.Button("Reject", variant="stop")

                seg_status = gr.Textbox(interactive=False, show_label=False)

                # ── Segmentation wiring ──
                seg_video_dd.change(
                    seg_on_video, inputs=seg_video_dd,
                    outputs=[seg_info, seg_frame_img, seg_video_player, seg_frame_num,
                             seg_frame_slider, seg_speak_hint],
                )
                seg_frame_slider.input(
                    _auto_grab_seg, inputs=[seg_video_dd, seg_frame_slider],
                    outputs=[seg_frame_num, seg_frame_img],
                )
                seg_frame_num.input(
                    lambda v: int(v), inputs=seg_frame_num, outputs=seg_frame_slider,
                )
                # ── Voice mode wiring ──
                seg_voice_btn.click(
                    seg_voice,
                    inputs=[seg_video_dd, seg_frame_num, seg_audio,
                            seg_voice_click_points],
                    outputs=[seg_voice_video_out, seg_voice_overlay, seg_voice_status,
                             sample_id],
                )
                seg_voice_accept_btn.click(seg_accept, inputs=[sample_id], outputs=seg_status)
                seg_voice_reject_btn.click(seg_reject, inputs=[sample_id], outputs=seg_status)
                # Voice-mode click accumulation
                seg_voice_click_img.select(
                    seg_voice_collect_click,
                    inputs=[seg_voice_click_points, seg_video_dd, seg_frame_num],
                    outputs=[seg_voice_click_points, seg_voice_click_img,
                             seg_voice_click_status],
                )
                seg_voice_clear_btn.click(
                    seg_voice_clear_clicks,
                    inputs=[seg_video_dd, seg_frame_num],
                    outputs=[seg_voice_click_points, seg_voice_click_img,
                             seg_voice_click_status],
                )
                # Load frame into voice-mode click image when video/frame changes
                seg_video_dd.change(
                    lambda v: processor.extract_frame(_video_path(v), 0) if v else None,
                    inputs=[seg_video_dd], outputs=[seg_voice_click_img],
                )
                seg_frame_slider.input(
                    lambda v, f: processor.extract_frame(_video_path(v), int(f)) if v else None,
                    inputs=[seg_video_dd, seg_frame_slider], outputs=[seg_voice_click_img],
                )

                # ── Click mode: load frame into click image when video/frame changes ──
                seg_video_dd.change(
                    lambda v: processor.extract_frame(_video_path(v), 0) if v else None,
                    inputs=[seg_video_dd], outputs=[seg_click_img],
                )
                seg_frame_slider.input(
                    lambda v, f: processor.extract_frame(_video_path(v), int(f)) if v else None,
                    inputs=[seg_video_dd, seg_frame_slider], outputs=[seg_click_img],
                )
                # Click mode: accumulate points on image
                seg_click_img.select(
                    seg_collect_click,
                    inputs=[seg_click_points, seg_video_dd, seg_frame_num],
                    outputs=[seg_click_points, seg_click_img, seg_click_status],
                )
                seg_clear_btn.click(
                    seg_clear_clicks, inputs=[], outputs=[seg_click_points, seg_click_status],
                )
                seg_click_btn.click(
                    seg_click_segment,
                    inputs=[seg_click_points, seg_video_dd, seg_frame_num],
                    outputs=[seg_click_video_out, seg_click_img, seg_click_status, sample_id,
                             seg_click_points, seg_click_status],
                )
                seg_click_accept_btn.click(seg_accept, inputs=[sample_id], outputs=seg_status)
                seg_click_reject_btn.click(seg_reject, inputs=[sample_id], outputs=seg_status)

            # ════════════════════════════════════════════════════
            # TAB 2: GROUND TRUTH
            # ════════════════════════════════════════════════════
            with gr.TabItem("Ground Truth"):
                gt_mask_state = gr.State(None)

                gr.Markdown(
                    "Create reference masks that experiments compare against.\n\n"
                    "GT must be **independent** of the voice pipeline — use only "
                    "auto-detect + brush here.\n\n"
                    "**1.** Pick video & frame → **2.** Auto-detect or brush → "
                    "**3.** Refine with brush → **4.** Save"
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        gt_video_dd = gr.Dropdown(choices=choices, label="Video", interactive=True)
                        gt_info = gr.Markdown("")
                        gt_frame_slider = gr.Slider(label="Frame", minimum=0, maximum=0, step=1, value=0)
                        gt_frame_num = gr.Number(label="Frame #", value=0, precision=0, minimum=0)
                        gr.Markdown("---")
                        gt_auto_btn = gr.Button("Auto-detect all structures", variant="secondary", size="lg")
                        gt_frame_note = gr.Textbox(interactive=False, show_label=False)
                    with gr.Column(scale=1):
                        gt_preview = gr.Image(label="Frame / result", type="numpy", height=350, interactive=False)
                    with gr.Column(scale=1):
                        gt_video_player = gr.Video(label="Video preview", height=350)

                gr.Markdown("---")
                gr.Markdown(
                    "**Brush refinement** — Paint **green** on targets, **red** on background."
                )
                gt_refine_status = gr.Textbox(interactive=False, show_label=False)

                with gr.Row():
                    gt_editor = gr.ImageEditor(
                        label="Brush corrections",
                        type="numpy", height=400,
                        brush=gr.Brush(
                            default_size=18,
                            colors=["#00ff00", "#ff0000"],
                            default_color="#00ff00",
                            color_mode="defaults",
                        ),
                        eraser=gr.Eraser(default_size=18),
                        sources=[],
                        layers=False,
                    )
                with gr.Row():
                    gt_refine_btn = gr.Button(
                        "Refine (MicroSAM from points)",
                        variant="secondary",
                    )
                    gt_direct_btn = gr.Button(
                        "Use brush as mask (pixel-exact)",
                        variant="secondary",
                    )

                with gr.Row():
                    gt_save_btn = gr.Button("Save as Ground Truth", variant="primary", size="lg")
                    gt_save_empty_btn = gr.Button("Save Empty GT (no bacteria)", variant="secondary", size="lg")
                gt_save_msg = gr.Textbox(interactive=False, show_label=False)

                with gr.Accordion("Progress", open=True):
                    gt_status_md = gr.Markdown(_gt_status_text())

                # ── GT wiring ──
                gt_video_dd.change(
                    gt_on_video, inputs=gt_video_dd,
                    outputs=[gt_info, gt_frame_num, gt_frame_slider,
                             gt_preview, gt_video_player, gt_editor, gt_refine_status, gt_mask_state, gt_status_md],
                )
                gt_frame_slider.input(
                    _auto_grab_gt, inputs=[gt_video_dd, gt_frame_slider],
                    outputs=[gt_frame_num, gt_preview, gt_editor,
                             gt_refine_status, gt_mask_state, gt_frame_note],
                )
                gt_frame_num.input(
                    lambda v: int(v), inputs=gt_frame_num, outputs=gt_frame_slider,
                )
                gt_auto_btn.click(
                    gt_auto, inputs=[gt_video_dd, gt_frame_num],
                    outputs=[gt_preview, gt_editor, gt_mask_state, gt_frame_note],
                )
                gt_refine_btn.click(
                    gt_refine_from_brush,
                    inputs=[gt_video_dd, gt_frame_num, gt_editor, gt_mask_state],
                    outputs=[gt_preview, gt_editor, gt_mask_state, gt_frame_note],
                )
                gt_direct_btn.click(
                    gt_direct_brush,
                    inputs=[gt_video_dd, gt_frame_num, gt_editor, gt_mask_state],
                    outputs=[gt_preview, gt_editor, gt_mask_state, gt_frame_note],
                )
                gt_save_btn.click(
                    gt_save, inputs=[gt_video_dd, gt_frame_num, gt_mask_state],
                    outputs=[gt_save_msg, gt_status_md],
                )
                gt_save_empty_btn.click(
                    gt_save_empty, inputs=[gt_video_dd, gt_frame_num],
                    outputs=[gt_save_msg, gt_status_md],
                )

    return demo


if __name__ == "__main__":
    demo_app = build_ui()
    demo_app.launch(
        server_name="127.0.0.1", server_port=7860, share=False,
        theme=gr.themes.Soft(), css=".compact-md p { margin: 4px 0; }",
    )
