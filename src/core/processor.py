"""
Voice-Guided Video Segmentation Pipeline
=========================================

Core components for the dissertation:
  "Voice-guided Video Segmentation:
   Enhancing Computer Vision Through Human Interaction"

Architecture
------------
1. VoiceTranscriber      – Whisper speech-to-text + prompt extraction
2. MicroSAMSegmenter     – MicroSAM (Nature Methods 2024) microscopy segmentation
3. HITLManager           – Human-in-the-loop data & active learning
4. SAM2VideoSegmenter    – SAM 2 temporal mask propagation
5. AIProcessor           – Main orchestrator

Human-in-the-loop (HITL) interaction drives segmentation: the user
clicks foreground/background points on a reference frame, MicroSAM
refines them into precise masks, and SAM 2 propagates those masks
across the full video.
"""

import json
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch



# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
from src import PROJECT_ROOT

HITL_DIR = PROJECT_ROOT / "hitl_data"
VIDEOS_DIR = PROJECT_ROOT / "videos"

# Medical-domain vocabulary used by the prompt extractor
_OBJECT_WORDS = {
    "cell", "cells", "bacterium", "bacteria", "nucleus", "nuclei",
    "membrane", "organism", "microbe", "pathogen", "colony",
    "rod", "sphere", "coccus", "bacillus", "spirillum",
    "blob", "particle", "cluster", "filament",
    "ecoli", "coli", "staphylococcus", "streptococcus",
    "yeast", "fungus", "spore", "clump", "aggregate",
    # Stained / control domain terms
    "stained", "unstained", "control", "fluorescent",
    "artefact", "artefacts", "artifact", "artifacts",
    "autofluorescence", "debris", "noise", "background",
    "highlighted", "bright", "dim", "faint",
}

# Multi-word organism names that Whisper may produce
_MULTI_WORD_MAP = {
    "e. coli": "ecoli",
    "e coli": "ecoli",
    "e.coli": "ecoli",
    "s. aureus": "staphylococcus",
    "s aureus": "staphylococcus",
    "staph aureus": "staphylococcus",
}

_DESCRIPTOR_WORDS = {
    "small", "large", "big", "tiny", "bright", "dark", "dim",
    "elongated", "round", "oval", "irregular", "moving",
    "floating", "dividing", "splitting", "growing", "shrinking",
    "thick", "thin", "dense", "sparse",
}
_SPATIAL_TERMS: Dict[str, Tuple[float, float, float, float]] = {
    "upper left":  (0.0, 0.0, 0.5, 0.5),
    "upper right": (0.5, 0.0, 1.0, 0.5),
    "lower left":  (0.0, 0.5, 0.5, 1.0),
    "lower right": (0.5, 0.5, 1.0, 1.0),
    "top left":    (0.0, 0.0, 0.5, 0.5),
    "top right":   (0.5, 0.0, 1.0, 0.5),
    "bottom left":  (0.0, 0.5, 0.5, 1.0),
    "bottom right": (0.5, 0.5, 1.0, 1.0),
    "top":    (0.0, 0.0, 1.0, 0.5),
    "bottom": (0.0, 0.5, 1.0, 1.0),
    "left":   (0.0, 0.0, 0.5, 1.0),
    "right":  (0.5, 0.0, 1.0, 1.0),
    "center": (0.25, 0.25, 0.75, 0.75),
    "middle": (0.25, 0.25, 0.75, 0.75),
}

# Overlay colours
_COLOURS = [
    (255, 50, 50),
    (50, 255, 50),
    (50, 120, 255),
    (255, 255, 50),
    (50, 255, 255),
    (255, 50, 255),
    (255, 160, 50),
    (50, 255, 160),
]

# ===================================================================
# Video Classification: Stained vs Control
# ===================================================================
# The video filenames encode the sample condition:
#   - B2A / B2B  → E. coli bacterial samples (fluorescent stain applied)
#   - 23C        → control samples (unstained, room temperature reference)
# This classification drives the guidance shown to the expert.

def classify_video(video_name: str) -> str:
    """Classify a video as 'ecoli', 'control', or 'external' from its path.

    Classification is by folder name only — the experimenter's
    organisational intent.  Filename codes (B2A, B2B, 23C) are
    batch/condition identifiers that do NOT reliably indicate
    stained-vs-control; the folder placement is authoritative.

      - Control-BAC2/  → control  (6 unstained videos)
      - E.Coli-BAC2/   → ecoli   (11 stained videos)
      - external/       → external
    """
    upper = video_name.upper()
    if "EXTERNAL" in upper:
        return "external"
    if "CONTROL" in upper:
        return "control"
    if "E.COLI" in upper or "ECOLI" in upper:
        return "ecoli"
    return "external"


def get_video_guidance(video_name: str) -> Dict[str, str]:
    """Return what-to-look-for guidance based on video classification.

    The expert needs to know what to look for because the fluorescent
    stain only partially highlights the bacteria — they appear as faint
    intensity variations that are easily confused with noise or artefacts.
    This guidance, combined with the expert's voice description, forms
    the semantic input that the model cannot provide on its own.
    """
    vtype = classify_video(video_name)

    if vtype == "ecoli":
        return {
            "type": "ecoli",
            "label": "E. coli sample",
            "what_to_look_for": (
                "Look for faintly highlighted structures that appear slightly "
                "brighter than the background. These are stained bacteria — "
                "but they are subtle. Distinguish them from:\n"
                "  • Staining artefacts (bright spots without cell morphology)\n"
                "  • Autofluorescence (diffuse glow, not localised)\n"
                "  • Debris or noise (random bright pixels)\n\n"
                "Describe what you see as you click: e.g. 'that faint cluster "
                "is stained E. coli' or 'that bright patch is just an artefact, "
                "ignore it'."
            ),
            "speak_prompt": (
                "Speak while clicking: identify stained bacteria vs artefacts. "
                "Example: 'stained E. coli cluster here — the dim rod shapes'"
            ),
        }
    elif vtype == "control":
        return {
            "type": "control",
            "label": "CONTROL sample (unstained)",
            "what_to_look_for": (
                "This is an unstained control. Any structures visible are "
                "unstained bacteria or background features. Use this as a "
                "reference for what the background looks like WITHOUT staining.\n\n"
                "Describe what you see: e.g. 'these are unstained cells, "
                "they have no fluorescent highlight' or 'this area is just "
                "background noise'."
            ),
            "speak_prompt": (
                "Speak while clicking: describe the unstained structures. "
                "Example: 'unstained bacteria here — no fluorescent signal'"
            ),
        }
    else:
        return {
            "type": "external",
            "label": "External video",
            "what_to_look_for": (
                "Describe the structures you observe — cells, bacteria, "
                "or other objects of interest. Your voice description "
                "guides what gets segmented."
            ),
            "speak_prompt": (
                "Describe what you see: e.g. 'cells in the center', "
                "'bacteria cluster on the right'"
            ),
        }


# ===================================================================
# Voice-Guided Mask Filtering
# ===================================================================
# This is the mechanism that makes voice structurally necessary.
# MicroSAM auto-segment finds ALL candidate structures in a frame,
# but it cannot distinguish stained bacteria from artefacts, debris,
# or autofluorescence — they are all "bright blobs" to the model.
# The expert's spoken description provides the semantic context
# (spatial location, target type, what to exclude) that selects
# which candidates are genuine targets.
#
# Scoring uses domain-specific heuristics (spatial, intensity,
# morphology) derived from the expert's voice description.

# Words indicating the user wants actual biological structures
_TARGET_WORDS = {
    "cell", "cells", "bacterium", "bacteria", "ecoli", "coli",
    "colony", "cluster", "rod", "bacillus", "microbe", "organism",
    "stained", "fluorescent", "highlighted",
    "yeast", "fungus", "spore", "clump", "aggregate",
    "nucleus", "nuclei", "membrane", "filament",
}
# Words indicating noise / non-target structures
_EXCLUDE_WORDS = {
    "artefact", "artefacts", "artifact", "artifacts",
    "debris", "noise", "background", "autofluorescence",
    "ignore", "not", "skip",
}


def filter_masks_by_voice(
    masks: List[np.ndarray],
    frame: np.ndarray,
    prompts: Dict[str, Any],
    video_type: str = "unknown",
    threshold: float = 0.25,
    voice_text: str = "",
    audio_input: Optional[Any] = None,
    scoring_mode: str = "auto",
) -> Tuple[List[np.ndarray], List[float]]:
    """Score and filter candidate masks using voice-derived heuristics.

    MicroSAM auto-segmentation detects all cell-like structures, but
    cannot distinguish stained bacteria from artefacts.  The expert's
    spoken description provides the semantic context (spatial location,
    target type, descriptors) used to score and select candidates.

    Parameters
    ----------
    masks : list of binary numpy arrays
    frame : BGR or grayscale image (same dimensions as masks)
    prompts : dict from ``VoiceTranscriber.extract_prompts()``
    video_type : 'stained', 'control', or 'unknown'
    threshold : minimum score to retain a mask (0–1)
    voice_text : raw transcription text
    audio_input : ``(sample_rate, waveform)`` tuple or ``None`` (unused)
    scoring_mode : ``'heuristic'`` | ``'none'``
        - ``'heuristic'`` (default): domain heuristic scoring
        - ``'none'``: return all masks with uniform scores (baseline)

    Returns
    -------
    (filtered_masks, scores) — masks sorted by descending score
    """
    if scoring_mode == "none":
        return masks, [0.5] * len(masks)

    return filter_masks_heuristic(
        masks, frame, prompts, video_type, threshold, voice_text)


def filter_masks_heuristic(
    masks: List[np.ndarray],
    frame: np.ndarray,
    prompts: Dict[str, Any],
    video_type: str = "unknown",
    threshold: float = 0.25,
    voice_text: str = "",
) -> Tuple[List[np.ndarray], List[float]]:
    """Heuristic mask filtering (original implementation, kept for ablation).

    Scoring uses domain-specific heuristics derived from the expert's
    spoken description:

      1. **Spatial** — centroid within described region vs outside.
      2. **Intensity** — brightness relative to background matches
         the expected target (stained bacteria are moderately bright;
         artefacts are very bright; background is dim).
      3. **Morphology** — size and aspect ratio vs descriptors.
      4. **Exclusion** — penalise artefact-like masks when the user
         indicates they want biological targets.

    Returns
    -------
    (filtered_masks, scores) — masks sorted by descending score
    """
    if not masks:
        return [], []

    # LLM action: "nothing" means no targets present
    action = prompts.get("action", "highlight")
    if action == "nothing":
        return [], []

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    bg_intensity = float(np.median(gray))

    spatial = prompts.get("spatial_region")
    classes = set(prompts.get("object_classes", []))
    descriptors = set(prompts.get("descriptors", []))

    wants_target = bool(classes & _TARGET_WORDS)
    wants_exclude = bool(classes & _EXCLUDE_WORDS)
    # LLM "exclude" action overrides keyword heuristic
    if action == "exclude":
        wants_exclude = True
        wants_target = False
    # If viewing an ecoli video and the user didn't explicitly ask for
    # artefacts, assume they want biological targets (Whisper often
    # mis-transcribes domain terms so keyword matching alone is unreliable).
    if video_type == "ecoli" and not wants_exclude:
        wants_target = True
    wants_bright = "bright" in descriptors
    wants_dim = bool(descriptors & {"dim", "faint", "dark"})
    wants_small = bool(descriptors & {"small", "tiny"})
    wants_large = bool(descriptors & {"large", "big"})
    wants_elongated = "elongated" in descriptors
    wants_round = bool(descriptors & {"round", "oval"})

    # ---- compute per-mask features ----
    features = []
    areas = []
    for mask in masks:
        # Ensure mask is 2-D (H, W) before computing features
        if mask.ndim == 3:
            m2d = np.squeeze(mask)
            if m2d.ndim == 3:          # channel-last (H, W, C)
                m2d = m2d[:, :, 0]
        else:
            m2d = mask
        coords = np.argwhere(m2d > 0)
        if len(coords) == 0:
            features.append(None)
            continue
        cy, cx = coords.mean(axis=0)
        area = len(coords)
        areas.append(area)
        mean_int = float(gray[m2d > 0].mean())
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        bw = max(float(x_max - x_min), 1.0)
        bh = max(float(y_max - y_min), 1.0)
        aspect = max(bw, bh) / min(bw, bh)
        features.append({
            "cx": cx / w,     # normalised 0–1
            "cy": cy / h,
            "area": area,
            "area_frac": area / (h * w),
            "intensity": mean_int,
            "rel_intensity": mean_int / max(bg_intensity, 1.0),
            "aspect": aspect,
        })

    median_area = float(np.median(areas)) if areas else 1.0

    # ---- score each mask ----
    scored: List[Tuple[np.ndarray, float]] = []
    for i, (mask, feat) in enumerate(zip(masks, features)):
        if feat is None:
            continue
        s = 1.0

        # 1. Spatial scoring
        if spatial is not None:
            sx1, sy1, sx2, sy2 = spatial
            if sx1 <= feat["cx"] <= sx2 and sy1 <= feat["cy"] <= sy2:
                s *= 1.0   # inside described region
            else:
                rcx, rcy = (sx1 + sx2) / 2, (sy1 + sy2) / 2
                dist = ((feat["cx"] - rcx) ** 2 + (feat["cy"] - rcy) ** 2) ** 0.5
                s *= max(0.1, 1.0 - dist * 1.5)

        # 2. Intensity scoring
        rel = feat["rel_intensity"]
        if wants_target and not wants_exclude:
            # Stained bacteria: moderately brighter than background
            if video_type == "ecoli":
                if 1.02 <= rel <= 2.0:
                    s *= 1.0
                elif rel > 2.0:
                    s *= 0.25    # likely artefact
                else:
                    s *= 0.4     # too dim
            elif video_type == "control":
                # Control: everything is unstained, keep all
                pass
            else:
                if 1.02 <= rel <= 2.5:
                    s *= 1.0
                elif rel > 2.5:
                    s *= 0.3
                else:
                    s *= 0.5
        elif wants_exclude:
            # User said "artefact" / "noise" — they want those
            if rel > 1.8:
                s *= 1.0
            else:
                s *= 0.3

        if wants_bright:
            s *= min(rel / 1.3, 1.0)
        if wants_dim:
            s *= max(1.0 - (rel - 0.8), 0.2)

        # 3. Morphology scoring
        if wants_small:
            s *= 1.0 if feat["area"] <= median_area else 0.5
        if wants_large:
            s *= 1.0 if feat["area"] >= median_area else 0.5
        if wants_elongated:
            s *= min(feat["aspect"] / 2.0, 1.0)
        if wants_round:
            s *= max(1.0 - (feat["aspect"] - 1.0) / 3.0, 0.2)

        # 4. Artefact penalty for target-seeking queries
        if wants_target and not wants_exclude:
            # Very tiny isolated spots are likely noise
            if feat["area_frac"] < 1e-5:
                s *= 0.3
            # Saturated spots are likely imaging artefacts
            if rel > 3.0:
                s *= 0.15

        # 5. Final score — pure heuristic
        scored.append((mask, float(np.clip(s, 0.0, 1.0))))

    # Filter below threshold
    kept = [(m, sc) for m, sc in scored if sc >= threshold]

    if not kept:
        # No masks met the threshold — return empty rather than
        # silently returning low-confidence masks that defeat filtering.
        return [], []

    kept.sort(key=lambda x: x[1], reverse=True)
    return [m for m, _ in kept], [sc for _, sc in kept]


# ===================================================================
# Fuzzy / Semantic Fallback for Prompt Extraction
# ===================================================================
def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings."""
    if len(a) < len(b):
        return _edit_distance(b, a)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[len(b)]


def _fuzzy_match_objects(words: List[str]) -> List[str]:
    """Match transcribed words to domain vocabulary using edit distance.

    Handles common Whisper transcription errors on domain-specific terms
    (e.g., 'nuclius' → 'nucleus', 'bactria' → 'bacteria') without
    requiring heavy models at prompt-extraction time.

    Returns matched object class names, or empty list if no close match.
    """
    matched: List[str] = []
    seen: set = set()
    for word in words:
        if len(word) < 3:
            continue
        best_term: Optional[str] = None
        best_dist = float("inf")
        for term in _OBJECT_WORDS:
            if len(term) < 3:
                continue
            dist = _edit_distance(word, term)
            # Allow up to ~30% character edits (minimum 1)
            threshold = max(1, len(term) // 3)
            if dist <= threshold and dist < best_dist:
                best_dist = dist
                best_term = term
        if best_term and best_term not in seen:
            matched.append(best_term)
            seen.add(best_term)
    return matched


# ===================================================================
# Voice Correction Commands
# ===================================================================
# Maps spoken correction phrases to actionable mask-refinement intents.
# This is where voice provides value beyond clicking: the expert can
# say "too big", "wrong object", "also segment the one to the right"
# and the system parses these into structured refinement operations
# that would each require multiple clicks to achieve manually.

_CORRECTION_PATTERNS: List[Tuple[str, str, Optional[str]]] = [
    # (regex_pattern, action, direction/parameter)
    # --- Size corrections ---
    (r"\b(too big|too large|mask is too big|shrink|smaller)\b", "erode", None),
    (r"\b(too small|too tiny|mask is too small|expand|bigger|grow)\b", "dilate", None),
    # --- Rejection ---
    (r"\b(wrong|not that|incorrect|bad mask|wrong object|redo)\b", "reject", None),
    # --- Spatial expansion: "also include the ... to the [direction]" ---
    (r"\b(include|add|also).*(to the right|on the right|right side)\b", "expand", "right"),
    (r"\b(include|add|also).*(to the left|on the left|left side)\b", "expand", "left"),
    (r"\b(include|add|also).*(above|on top|upper)\b", "expand", "up"),
    (r"\b(include|add|also).*(below|underneath|lower|bottom)\b", "expand", "down"),
    # --- Quality acceptance ---
    (r"\b(good|correct|perfect|accept|looks right|that's right)\b", "accept", None),
    # --- Merge ---
    (r"\b(merge|combine|join|connect)\b", "merge", None),
    # --- Split ---
    (r"\b(split|separate|divide the mask)\b", "split", None),
]


def parse_voice_correction(text: str) -> Dict[str, Any]:
    """Parse a spoken correction command into a structured refinement action.

    Returns a dict with:
        action   – 'erode' | 'dilate' | 'reject' | 'expand' | 'accept' |
                   'merge' | 'split' | 'none'
        direction – optional spatial direction for 'expand'
        raw_text  – the original transcription
        confidence – how confident the parse is (1.0 = exact match)
    """
    lower = text.lower().strip()
    for pattern, action, param in _CORRECTION_PATTERNS:
        if re.search(pattern, lower):
            return {
                "action": action,
                "direction": param,
                "raw_text": text,
                "confidence": 1.0,
            }
    return {
        "action": "none",
        "direction": None,
        "raw_text": text,
        "confidence": 0.0,
    }


def apply_mask_correction(
    mask: np.ndarray,
    action: str,
    direction: Optional[str] = None,
    kernel_size: int = 15,
) -> np.ndarray:
    """Apply a voice-parsed correction action to a binary mask.

    Supports: erode, dilate, expand (directional dilation).
    Returns the corrected mask.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    if action == "erode":
        return cv2.erode(mask, kernel, iterations=1)
    elif action == "dilate":
        return cv2.dilate(mask, kernel, iterations=1)
    elif action == "expand" and direction:
        # Directional dilation: shift mask toward the specified direction
        h, w = mask.shape[:2]
        shift = kernel_size
        dx, dy = 0, 0
        if direction == "right":
            dx = shift
        elif direction == "left":
            dx = -shift
        elif direction == "up":
            dy = -shift
        elif direction == "down":
            dy = shift
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(mask, M, (w, h))
        # Union of original mask and shifted version
        return np.maximum(mask, shifted)
    return mask


# ===================================================================
# Image Preprocessing (CLAHE / Denoising)
# ===================================================================
def preprocess_microscopy_frame(frame_rgb: np.ndarray) -> np.ndarray:
    """Apply CLAHE and denoising to handle dark, noisy microscopy frames."""
    # Convert to LAB to safely apply CLAHE to the lightness channel
    lab = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    # Merge and convert back to RGB
    limg = cv2.merge((cl, a, b))
    enhanced_rgb = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    
    # Mild denoising
    denoised_rgb = cv2.fastNlMeansDenoisingColored(enhanced_rgb, None, 3, 3, 7, 21)
    return denoised_rgb

# ===================================================================
# LLM Intent Parser
# ===================================================================
class LLMIntentParser:
    """Small local LLM for structured voice intent parsing.

    Replaces brittle keyword matching with natural-language understanding.
    The model is loaded lazily on first use and kept on CPU to avoid
    competing with MicroSAM / SAM 2 for GPU VRAM.
    """

    _SYSTEM_PROMPT = (
        "You parse spoken descriptions from a microscopy expert into JSON.\n"
        "Output ONLY a JSON object with these fields:\n"
        '- "action": "highlight" (segment these objects), '
        '"exclude" (do NOT segment these), or '
        '"nothing" (no relevant objects present)\n'
        '- "objects": list of object types, e.g. ["bacteria","colony"]\n'
        '- "spatial": location string if mentioned (e.g. "upper left"), else null\n'
        '- "descriptors": adjective list (e.g. ["bright","large"]), else []\n\n'
        "Examples:\n"
        'Input: "stained E. coli cluster upper right"\n'
        'Output: {"action":"highlight","objects":["ecoli","cluster"],'
        '"spatial":"upper right","descriptors":["stained"]}\n\n'
        'Input: "no bacteria present"\n'
        'Output: {"action":"nothing","objects":[],"spatial":null,"descriptors":[]}\n\n'
        'Input: "ignore the bright artefacts"\n'
        'Output: {"action":"exclude","objects":["artefacts"],'
        '"spatial":null,"descriptors":["bright"]}\n\n'
        'Input: "bacteria everywhere except the noise in the corner"\n'
        'Output: {"action":"highlight","objects":["bacteria"],'
        '"spatial":null,"descriptors":[]}\n\n'
        'Input: "dim cells on the left side"\n'
        'Output: {"action":"highlight","objects":["cells"],'
        '"spatial":"left","descriptors":["dim"]}\n\n'
        'Input: "nothing here just background"\n'
        'Output: {"action":"nothing","objects":[],"spatial":null,"descriptors":[]}\n\n'
        'Input: "there are some bright spots but no real cells"\n'
        'Output: {"action":"nothing","objects":[],"spatial":null,"descriptors":[]}\n'
    )

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    ):
        self.model_id = model_id
        self._pipeline = None
        self._loaded = False

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        try:
            from transformers import pipeline as hf_pipeline

            print(f"[LLM] Loading intent parser ({self.model_id}) …")
            self._pipeline = hf_pipeline(
                "text-generation",
                model=self.model_id,
                torch_dtype=torch.float16,
                device_map="cpu",
            )
            self._loaded = True
            print("[LLM] Intent parser ready.")
            return True
        except Exception as exc:
            print(f"[LLM] Failed to load intent parser: {exc}")
            return False

    def parse(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse voice transcription into structured intent.

        Returns dict with action/objects/spatial/descriptors or None on failure.
        """
        if not self._ensure_loaded():
            return None

        messages = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]

        try:
            output = self._pipeline(
                messages,
                max_new_tokens=120,
                do_sample=False,
                return_full_text=False,
            )
            raw = output[0]["generated_text"]
            # pipeline may return list-of-dicts (chat format)
            if isinstance(raw, list):
                raw = raw[-1].get("content", "") if raw else ""

            # Extract the first JSON object from the response
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start < 0 or end <= start:
                print(f"[LLM] No JSON in response: {raw!r}")
                return None

            parsed = json.loads(raw[start:end])

            action = parsed.get("action", "highlight")
            if action not in ("highlight", "exclude", "nothing"):
                action = "highlight"

            objects = parsed.get("objects", [])
            if not isinstance(objects, list):
                objects = [str(objects)]

            spatial = parsed.get("spatial")
            if spatial is not None:
                spatial = str(spatial)

            descriptors = parsed.get("descriptors", [])
            if not isinstance(descriptors, list):
                descriptors = [str(descriptors)]

            print(f"[LLM] Parsed: action={action}, objects={objects}, "
                  f"spatial={spatial}, descriptors={descriptors}")
            return {
                "action": action,
                "objects": objects,
                "spatial": spatial,
                "descriptors": descriptors,
            }
        except (json.JSONDecodeError, KeyError, IndexError) as exc:
            print(f"[LLM] JSON parse failed: {exc}")
        except Exception as exc:
            print(f"[LLM] Inference failed: {exc}")

        return None


# ===================================================================
# 1. VoiceTranscriber
# ===================================================================
class VoiceTranscriber:
    """Whisper-based speech-to-text with medical prompt extraction."""

    def __init__(self, model_id: str = "openai/whisper-base"):
        self.model_id = model_id
        self._processor = None
        self._model = None
        self._loaded = False
        self.llm_parser: Optional[LLMIntentParser] = None

    # ------ loading ------
    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        try:
            from transformers import WhisperProcessor, WhisperForConditionalGeneration

            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[Voice] Loading Whisper ({self.model_id}) …")
            self._processor = WhisperProcessor.from_pretrained(self.model_id)
            self._model = WhisperForConditionalGeneration.from_pretrained(
                self.model_id
            ).to(device)
            self._device = device
            self._loaded = True
            print("[Voice] Whisper ready.")
            return True
        except Exception as exc:
            print(f"[Voice] Failed to load Whisper: {exc}")
            return False

    # ------ transcribe ------
    def transcribe(self, audio_input) -> Tuple[str, str]:
        """Transcribe audio.

        *audio_input* may be:
        - ``(sample_rate, np.ndarray)`` tuple from Gradio microphone
        - a file-path string

        Returns ``(text, status_message)``.
        """
        if not self._ensure_loaded():
            return "", "Whisper model not available"

        try:
            if isinstance(audio_input, (list, tuple)):
                sr, data = int(audio_input[0]), np.asarray(audio_input[1])
                if data.dtype != np.float32:
                    if np.issubdtype(data.dtype, np.integer):
                        data = data.astype(np.float32) / max(
                            np.iinfo(data.dtype).max, 1
                        )
                    else:
                        data = data.astype(np.float32)
                if data.ndim > 1:
                    data = data.mean(axis=1)
            else:
                import librosa
                data, sr = librosa.load(str(audio_input), sr=16000)

            # Resample to 16kHz if needed
            if sr != 16000:
                import librosa
                data = librosa.resample(data, orig_sr=sr, target_sr=16000)

            inputs = self._processor(
                data, sampling_rate=16000, return_tensors="pt"
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                predicted_ids = self._model.generate(**inputs)
            text = self._processor.batch_decode(
                predicted_ids, skip_special_tokens=True
            )[0].strip()

            if not text:
                return "", "Whisper returned empty text"
            return text, "Transcription OK"
        except Exception as exc:
            return "", f"Transcription failed: {exc}"

    # ------ prompt extraction ------
    @staticmethod
    def extract_prompts(text: str) -> Dict[str, Any]:
        """Extract structured segmentation prompts from free-form text.

        Uses a two-stage approach:
          1. Exact vocabulary matching against domain-specific terms.
          2. Semantic similarity fallback via sentence-level fuzzy matching
             when exact matching finds nothing — handles Whisper
             transcription errors on domain terminology.

        Returns
        -------
        dict with keys:
            object_classes  – candidate class names
            spatial_region  – optional normalised (x1,y1,x2,y2) hint
            descriptors     – adjectives / action words
            full_text       – the raw transcription
            match_method    – 'exact' or 'fuzzy'
        """
        lower = text.lower()

        # Normalise multi-word organism names before splitting
        for phrase, replacement in _MULTI_WORD_MAP.items():
            lower = lower.replace(phrase, replacement)

        words = re.findall(r"\b\w+\b", lower)

        # Stage 1: exact vocabulary match
        classes: List[str] = []
        seen: set = set()
        for w in words:
            if w in _OBJECT_WORDS and w not in seen:
                classes.append(w)
                seen.add(w)

        match_method = "exact"

        # Stage 2: fuzzy / semantic fallback when exact match fails
        if not classes:
            classes = _fuzzy_match_objects(words)
            if classes:
                match_method = "fuzzy"

        if not classes:
            classes = ["cell"]
            match_method = "default"

        # Spatial hint (prefer longer matches first)
        spatial: Optional[Tuple[float, float, float, float]] = None
        for term in sorted(_SPATIAL_TERMS, key=len, reverse=True):
            if term in lower:
                spatial = _SPATIAL_TERMS[term]
                break

        # Descriptors
        descriptors = [w for w in words if w in _DESCRIPTOR_WORDS]

        return {
            "object_classes": classes,
            "spatial_region": spatial,
            "descriptors": descriptors,
            "full_text": text,
            "match_method": match_method,
            "action": "highlight",
        }

    # ------ LLM-augmented intent parsing ------
    def parse_voice(self, text: str) -> Dict[str, Any]:
        """Extract structured prompts with LLM intent parsing.

        Tries the LLM parser first for robust natural-language
        understanding (negation, exclusion, complex descriptions).
        Falls back to keyword extraction on failure.
        """
        if self.llm_parser is not None:
            result = self.llm_parser.parse(text)
            if result is not None:
                # Convert spatial string → normalised region tuple
                spatial: Optional[Tuple[float, float, float, float]] = None
                if result["spatial"]:
                    sp_lower = result["spatial"].lower()
                    for term in sorted(_SPATIAL_TERMS, key=len, reverse=True):
                        if term in sp_lower:
                            spatial = _SPATIAL_TERMS[term]
                            break
                return {
                    "action": result["action"],
                    "object_classes": (
                        result["objects"] if result["objects"] else ["cell"]
                    ),
                    "spatial_region": spatial,
                    "descriptors": result["descriptors"],
                    "full_text": text,
                    "match_method": "llm",
                }
        # Fallback to keyword extraction
        return self.extract_prompts(text)


# ===================================================================
# 1b. VoiceConfidenceAnalyser – prosodic feature extraction
# ===================================================================
class VoiceConfidenceAnalyser:
    """Extract basic speech features to estimate annotator confidence.

    This is a lightweight supplementary signal, not a primary feature.
    The main value of voice is concurrent semantic+spatial input;
    confidence estimation is a minor addition.

    Features extracted:
      - **Speech rate** (words / second): slower → uncertain
      - **Pause ratio**: fraction of silent frames → hesitation
      - **Filler words** ("um", "uh", etc.): more → less confident
    """

    # Common English filler / hedge words
    _FILLERS = {"um", "uh", "uh", "er", "like", "you know", "i think",
                "maybe", "perhaps", "i guess", "sort of", "kind of",
                "i suppose", "not sure", "possibly"}

    # Equal weights for the three features
    _W_RATE = 1.0 / 3
    _W_PAUSE = 1.0 / 3
    _W_FILLER = 1.0 / 3

    @staticmethod
    def _prep_audio(audio_input) -> Tuple[np.ndarray, int]:
        """Normalise Gradio mic input to float32 mono + sample rate."""
        if isinstance(audio_input, (tuple, list)):
            sr, data = int(audio_input[0]), np.array(audio_input[1])
        else:
            raise ValueError("Expected (sample_rate, array) tuple")
        if data.dtype != np.float32:
            if np.issubdtype(data.dtype, np.integer):
                data = data.astype(np.float32) / max(np.iinfo(data.dtype).max, 1)
            else:
                data = data.astype(np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data, sr

    @classmethod
    def _speech_rate(cls, text: str, duration_s: float) -> float:
        """Words per second."""
        words = text.strip().split()
        if duration_s <= 0:
            return 0.0
        return len(words) / duration_s

    @classmethod
    def _pause_ratio(cls, audio: np.ndarray, sr: int,
                     frame_ms: int = 30, threshold_db: float = -40.0) -> float:
        """Fraction of audio frames below an energy threshold (silence)."""
        frame_len = int(sr * frame_ms / 1000)
        if frame_len == 0 or len(audio) < frame_len:
            return 0.0
        n_frames = len(audio) // frame_len
        silent = 0
        ref = max(np.max(np.abs(audio)), 1e-10)
        for i in range(n_frames):
            chunk = audio[i * frame_len : (i + 1) * frame_len]
            rms = np.sqrt(np.mean(chunk ** 2))
            db = 20 * np.log10(max(rms / ref, 1e-10))
            if db < threshold_db:
                silent += 1
        return silent / max(n_frames, 1)

    @classmethod
    def _filler_ratio(cls, text: str) -> float:
        """Fraction of words that are filler / hedge words."""
        lower = text.lower()
        words = lower.split()
        if not words:
            return 0.0
        # Count multi-word fillers first
        filler_count = 0
        for filler in cls._FILLERS:
            if " " in filler:
                filler_count += lower.count(filler)
        # Single-word fillers
        single_fillers = {f for f in cls._FILLERS if " " not in f}
        for w in words:
            if w in single_fillers:
                filler_count += 1
        return min(filler_count / len(words), 1.0)

    @classmethod
    def analyse(cls, audio_input, text: str) -> Dict[str, Any]:
        """Compute speech features and a combined confidence score.

        Parameters
        ----------
        audio_input : tuple
            ``(sample_rate, np.ndarray)`` from Gradio microphone.
        text : str
            The Whisper transcription of the same audio.

        Returns
        -------
        dict with keys:
            speech_rate     – words per second
            pause_ratio     – fraction of silent frames (0-1)
            filler_ratio    – filler words / total words (0-1)
            confidence      – combined score (0-1, higher = more confident)
            features_text   – human-readable summary
        """
        try:
            audio, sr = cls._prep_audio(audio_input)
        except Exception:
            return {
                "speech_rate": 0.0, "pause_ratio": 0.0,
                "filler_ratio": 0.0,
                "confidence": 0.5, "features_text": "Audio analysis unavailable",
            }

        duration = len(audio) / max(sr, 1)
        rate = cls._speech_rate(text, duration)
        pause = cls._pause_ratio(audio, sr)
        filler = cls._filler_ratio(text)

        # Confidence components (each 0-1, higher = more confident):
        rate_score = max(0.0, min(1.0, 1.0 - abs(rate - 2.5) / 2.5))
        pause_score = max(0.0, 1.0 - pause * 2)
        filler_score = max(0.0, 1.0 - filler * 3)

        confidence = (
            cls._W_RATE * rate_score
            + cls._W_PAUSE * pause_score
            + cls._W_FILLER * filler_score
        )
        confidence = round(max(0.0, min(1.0, confidence)), 3)

        features_text = (
            f"Speech rate: {rate:.1f} wps  |  "
            f"Pauses: {pause:.0%}  |  "
            f"Fillers: {filler:.0%}\n"
            f"Voice confidence: {confidence:.0%}"
        )

        return {
            "speech_rate": round(rate, 2),
            "pause_ratio": round(pause, 3),
            "filler_ratio": round(filler, 3),
            "confidence": confidence,
            "features_text": features_text,
        }


# ===================================================================
# 2. MicroSAMSegmenter
# ===================================================================
class MicroSAMSegmenter:
    """MicroSAM (Nature Methods 2024) microscopy-tuned segmentation.

    Uses the ``vit_b_lm`` checkpoint (ViT-Base, Light Microscopy).
    Supports:
      - automatic instance segmentation  (no prompts)
      - box-prompted segmentation
      - point-prompted segmentation
    """

    MODEL_TYPE = "vit_b_lm"

    def __init__(self):
        self._predictor = None
        self._segmenter = None
        self._loaded = False
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        # Cache the last image embeddings to avoid recomputation
        self._last_image_hash: Optional[int] = None

    # ------ lazy loading ------
    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        try:
            from micro_sam.automatic_segmentation import get_predictor_and_segmenter

            print(f"[MicroSAM] Loading {self.MODEL_TYPE} …")
            self._predictor, self._segmenter = get_predictor_and_segmenter(
                model_type=self.MODEL_TYPE,
                # checkpoint_path is auto-downloaded by micro_sam
            )
            self._loaded = True
            print("[MicroSAM] Ready.")
            return True
        except Exception as exc:
            print(f"[MicroSAM] Failed to load: {exc}")
            return False

    def _set_image(self, image: np.ndarray) -> None:
        """Compute image embeddings (cached by hash)."""
        img_hash = hash(image.tobytes())  # full-image hash for cache correctness
        if img_hash == self._last_image_hash:
            return  # already embedded
        from micro_sam.util import precompute_image_embeddings, set_precomputed

        image_embeddings = precompute_image_embeddings(
            self._predictor, image, ndim=2,
        )
        set_precomputed(self._predictor, image_embeddings)
        self._last_image_hash = img_hash

    # ------ automatic (no prompts) ------
    def auto_segment(
        self, image: np.ndarray,
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """Run automatic instance segmentation.

        Returns ``(masks_list, label_image)`` where *label_image* has a
        unique integer per instance (0 = background).
        """
        if not self._ensure_loaded():
            return [], np.zeros(image.shape[:2], dtype=np.int32)

        from micro_sam.automatic_segmentation import automatic_instance_segmentation

        label_image = automatic_instance_segmentation(
            self._predictor,
            self._segmenter,
            input_path=image,
            ndim=2,
        )
        masks = self._labels_to_masks(label_image)
        return masks, label_image

    # ------ point-prompted ------
    def segment_with_points(
        self,
        image: np.ndarray,
        points: List[List[int]],
        labels: List[int],
    ) -> List[np.ndarray]:
        """Segment using point prompts.

        *points* is ``[[x, y], ...]`` and *labels* is ``[1, ...]``
        where 1 = foreground, 0 = background.

        Each foreground point is treated as a separate object and
        segmented individually.  Background points (label 0) are
        passed alongside every foreground point to suppress regions.

        Returns a list of binary masks ``(H, W)`` – one per
        foreground point.
        """
        if not self._ensure_loaded() or not points:
            return []
        try:
            from micro_sam.prompt_based_segmentation import segment_from_points

            self._set_image(image)

            bg_pts = [
                (p, l) for p, l in zip(points, labels) if l == 0
            ]
            fg_pts = [
                (p, l) for p, l in zip(points, labels) if l != 0
            ]
            if not fg_pts:
                return []

            masks: List[np.ndarray] = []
            for fg_p, fg_l in fg_pts:
                # Build prompt: this foreground point + all background
                batch_pts = [fg_p] + [p for p, _ in bg_pts]
                batch_lbls = [fg_l] + [l for _, l in bg_pts]
                pts = np.array(batch_pts, dtype=np.float32)
                lbls = np.array(batch_lbls, dtype=np.int32)
                mask = segment_from_points(self._predictor, pts, lbls)
                mask = np.squeeze(mask)  # (1, H, W) -> (H, W)
                masks.append((mask > 0).astype(np.uint8))
            return masks
        except Exception as exc:
            print(f"[MicroSAM] Point segmentation failed: {exc}")
            return []

    # ------ helpers ------
    @staticmethod
    def _labels_to_masks(label_image: np.ndarray) -> List[np.ndarray]:
        """Convert a label image (int per instance) to a list of binary masks."""
        masks: List[np.ndarray] = []
        for uid in np.unique(label_image):
            if uid == 0:
                continue
            masks.append((label_image == uid).astype(np.uint8))
        return masks


# ===================================================================
# 3. (CaptionGenerator / BLIP removed — produced uninformative
#    captions on microscopy data.)
# ===================================================================


# ===================================================================
# 4. HITLManager
# ===================================================================
class HITLManager:
    """Human-in-the-Loop data management and active learning."""

    def __init__(self, data_dir: str = "hitl_data"):
        self.root = Path(data_dir)
        self.samples_dir = self.root / "samples"
        self.labels_file = self.root / "labels.jsonl"
        self.samples_file = self.root / "samples.jsonl"
        self.stats_file = self.root / "prompt_stats.json"
        self.samples_dir.mkdir(parents=True, exist_ok=True)

    # ---------- sample creation ----------
    def create_sample(
        self,
        video_path: str,
        frame_idx: int,
        frame_rgb: np.ndarray,
        voice_text: str,
        text_prompts: List[str],
        boxes: List[List[float]],
        scores: List[float],
        masks: List[np.ndarray],
        mode: str = "voice_guided",
        voice_confidence: Optional[Dict[str, Any]] = None,
    ) -> str:
        sid = uuid.uuid4().hex
        sdir = self.samples_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)

        # Save frame
        cv2.imwrite(str(sdir / "frame.png"), cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

        # Save raw audio if provided (needed for training the audio encoder)
        if hasattr(self, '_pending_audio') and self._pending_audio is not None:
            try:
                import soundfile as sf
                a_sr, a_data = self._pending_audio
                sf.write(str(sdir / "audio.wav"), a_data, a_sr)
            except Exception:
                pass
            self._pending_audio = None

        # Save each mask
        for i, mask in enumerate(masks):
            cv2.imwrite(str(sdir / f"mask_{i}.png"), (mask * 255).astype(np.uint8))

        # Save overlay
        overlay = create_overlay(frame_rgb, masks, boxes, scores)
        cv2.imwrite(
            str(sdir / "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        )

        # Frame-quality features
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        record = {
            "id": sid,
            "timestamp": int(time.time()),
            "video_path": str(video_path),
            "frame_idx": frame_idx,
            "voice_text": voice_text,
            "text_prompts": text_prompts,
            "mode": mode,
            "num_detections": len(boxes),
            "num_masks": len(masks),
            "boxes": boxes,
            "scores": scores,
            "brightness": float(np.mean(gray)),
            "contrast": float(np.std(gray)),
            "edge_density": float(np.mean(cv2.Canny(gray, 50, 150) > 0)),
            "human_verified": False,
            "accepted": None,
            "label": "",
            "human_corrections": 0,
            "correction_history": [],
            "voice_confidence": voice_confidence or {},
        }
        with open(self.samples_file, "a") as fh:
            fh.write(json.dumps(record) + "\n")
        return sid

    # ---------- corrections ----------
    def save_correction(
        self,
        sample_id: str,
        corrected_mask: np.ndarray,
        correction_type: str = "click_refine",
        voice_feedback: str = "",
    ) -> bool:
        sdir = self.samples_dir / sample_id
        if not sdir.exists():
            return False
        existing = list(sdir.glob("correction_*.png"))
        idx = len(existing)
        cv2.imwrite(
            str(sdir / f"correction_{idx}.png"),
            (corrected_mask * 255).astype(np.uint8),
        )
        self._update_record(
            sample_id,
            {"human_verified": True, "human_corrections": idx + 1},
            append_correction={
                "type": correction_type,
                "voice_feedback": voice_feedback,
                "timestamp": int(time.time()),
                "idx": idx,
            },
        )
        return True

    def accept_sample(self, sample_id: str, label: str = "") -> bool:
        return self._update_record(
            sample_id, {"human_verified": True, "accepted": True, "label": label}
        )

    def reject_sample(self, sample_id: str, reason: str = "") -> bool:
        return self._update_record(
            sample_id,
            {"human_verified": True, "accepted": False, "rejection_reason": reason},
        )

    # ---------- queries ----------
    def get_all_samples(self) -> List[Dict]:
        if not self.samples_file.exists():
            return []
        out: List[Dict] = []
        with open(self.samples_file) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return out

    def get_sample(self, sample_id: str) -> Optional[Dict]:
        for s in self.get_all_samples():
            if s.get("id") == sample_id:
                return s
        return None

    def get_dataset_stats(self) -> Dict:
        samples = self.get_all_samples()
        if not samples:
            return {"total_samples": 0}
        verified = [s for s in samples if s.get("human_verified")]
        accepted = [s for s in verified if s.get("accepted")]
        modes: Dict[str, int] = {}
        for s in samples:
            m = s.get("mode", "unknown")
            modes[m] = modes.get(m, 0) + 1
        return {
            "total_samples": len(samples),
            "human_verified": len(verified),
            "accepted": len(accepted),
            "unreviewed": len(samples) - len(verified),
            "by_mode": modes,
            "avg_detections": round(
                float(np.mean([s.get("num_detections", 0) for s in samples])), 2
            ),
            "avg_corrections": round(
                float(
                    np.mean(
                        [s.get("human_corrections", 0) for s in verified]
                    )
                )
                if verified
                else 0,
                2,
            ),
        }

    def get_prompt_stats(self) -> Dict:
        if not self.stats_file.exists():
            return {}
        with open(self.stats_file) as fh:
            return json.load(fh)

    def get_unreviewed_ids(self) -> List[str]:
        return [
            s["id"]
            for s in self.get_all_samples()
            if not s.get("human_verified")
        ]

    # ---------- ground truth management ----------
    def save_ground_truth(
        self,
        video_name: str,
        frame_idx: int,
        mask: np.ndarray,
    ) -> str:
        """Save a manually annotated ground truth mask.

        Returns the path to the saved mask file.
        """
        gt_dir = self.root / "ground_truth" / video_name
        gt_dir.mkdir(parents=True, exist_ok=True)
        fname = f"gt_frame_{frame_idx:05d}.png"
        path = gt_dir / fname
        cv2.imwrite(str(path), (mask * 255).astype(np.uint8))

        # Update GT index
        index_file = gt_dir / "index.jsonl"
        record = {
            "video_name": video_name,
            "frame_idx": frame_idx,
            "mask_path": str(path),
            "timestamp": int(time.time()),
        }
        with open(index_file, "a") as fh:
            fh.write(json.dumps(record) + "\n")
        return str(path)

    def load_ground_truth(
        self,
        video_name: str,
    ) -> Dict[int, np.ndarray]:
        """Load all ground truth masks for a video.

        Returns ``{frame_idx: binary_mask}``
        """
        gt_dir = self.root / "ground_truth" / video_name
        index_file = gt_dir / "index.jsonl"
        if not index_file.exists():
            return {}
        gt_masks: Dict[int, np.ndarray] = {}
        with open(index_file) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                mask_path = rec["mask_path"]
                frame_idx = rec["frame_idx"]
                if Path(mask_path).exists():
                    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    if m is not None:
                        gt_masks[frame_idx] = (m > 127).astype(np.uint8)
        return gt_masks

    def list_ground_truth_videos(self) -> List[str]:
        """Return video names that have ground truth annotations."""
        gt_root = self.root / "ground_truth"
        if not gt_root.exists():
            return []
        return [
            d.name for d in sorted(gt_root.iterdir())
            if d.is_dir() and (d / "index.jsonl").exists()
        ]

    def get_ground_truth_summary(self) -> Dict[str, int]:
        """Return {video_name: num_annotated_frames} for all GT data."""
        gt_root = self.root / "ground_truth"
        if not gt_root.exists():
            return {}
        summary: Dict[str, int] = {}
        for d in sorted(gt_root.iterdir()):
            if d.is_dir():
                index = d / "index.jsonl"
                if index.exists():
                    with open(index) as fh:
                        count = sum(1 for line in fh if line.strip())
                    summary[d.name] = count
        return summary

    def get_active_learning_candidates(self, n: int = 5) -> List[Dict]:
        """Select the *n* samples most in need of human review.

        Priority factors:
          - Low mask confidence (detection uncertainty)
          - High edge density (complex scenes)
          - Low voice confidence (annotator was uncertain/hesitant)
        """
        samples = self.get_all_samples()
        unreviewed = [s for s in samples if not s.get("human_verified")]
        if not unreviewed:
            return sorted(
                [s for s in samples if s.get("human_verified")],
                key=lambda s: min(s.get("scores") or [1.0]),
            )[:n]
        for s in unreviewed:
            min_c = min(s.get("scores") or [0.5])
            vc = s.get("voice_confidence", {}).get("confidence", 0.5)
            s["_priority"] = (
                (1 - min_c)
                + s.get("edge_density", 0) * 0.5
                + (1 - vc) * 0.3  # supplementary voice confidence signal
            )
        unreviewed.sort(key=lambda s: s.get("_priority", 0), reverse=True)
        return unreviewed[:n]

    # ---------- prompt stats ----------
    def update_prompt_stats(
        self, prompt: str, detections: int, masks: int
    ) -> None:
        stats: Dict = {}
        if self.stats_file.exists():
            with open(self.stats_file) as fh:
                stats = json.load(fh)
        if prompt not in stats or "total_detections" not in stats[prompt]:
            stats[prompt] = {
                "count": 0,
                "total_detections": 0,
                "total_masks": 0,
            }
        stats[prompt]["count"] += 1
        stats[prompt]["total_detections"] += detections
        stats[prompt]["total_masks"] += masks
        with open(self.stats_file, "w") as fh:
            json.dump(stats, fh, indent=2)

    # ---------- internals ----------
    def _update_record(
        self,
        sample_id: str,
        updates: Dict,
        append_correction: Optional[Dict] = None,
    ) -> bool:
        if not self.samples_file.exists():
            return False
        lines: List[str] = []
        found = False
        with open(self.samples_file) as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                if rec.get("id") == sample_id:
                    rec.update(updates)
                    if append_correction:
                        hist = rec.get("correction_history", [])
                        hist.append(append_correction)
                        rec["correction_history"] = hist
                    found = True
                lines.append(json.dumps(rec))
        if found:
            with open(self.samples_file, "w") as fh:
                fh.write("\n".join(lines) + "\n")
        return found


# ===================================================================
# Overlay helper (shared)
# ===================================================================
def create_overlay(
    frame_rgb: np.ndarray,
    masks: List[np.ndarray],
    boxes: List[List[float]],
    scores: Optional[List[float]] = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """Render masks + boxes on *frame_rgb* and return the composited image."""
    vis = frame_rgb.copy().astype(np.float32)
    h, w = vis.shape[:2]
    _contour_list = []  # (contours, colour) pairs

    for i, mask in enumerate(masks):
        colour = _COLOURS[i % len(_COLOURS)]
        m = mask
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.float32), (w, h))
        binary = m > 0.5
        for c in range(3):
            vis[:, :, c] = np.where(
                binary,
                vis[:, :, c] * (1 - alpha) + colour[c] * alpha,
                vis[:, :, c],
            )
        # Collect contours for drawing after uint8 conversion
        contours, _ = cv2.findContours(
            binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        _contour_list.append((contours, colour))

    vis = np.clip(vis, 0, 255).astype(np.uint8)

    # Draw mask contours on the final uint8 image
    for contours, colour in _contour_list:
        cv2.drawContours(vis, contours, -1, colour, 1)

    for i, box in enumerate(boxes):
        colour = _COLOURS[i % len(_COLOURS)]
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), colour, 2)
        label = f"{scores[i]:.2f}" if scores and i < len(scores) else ""
        if label:
            cv2.putText(
                vis, label, (x1, max(y1 - 4, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA,
            )

    return vis


# ===================================================================
# 7. SAM2VideoSegmenter  (temporal propagation)
# ===================================================================
class SAM2VideoSegmenter:
    """SAM 2 video object segmentation with temporal mask propagation.

    Given prompts (boxes / points / masks) on a reference frame, SAM 2
    propagates segmentation across all video frames using memory-based
    attention, producing temporally coherent masks.
    """

    MODEL_CFG = "facebook/sam2-hiera-tiny"

    def __init__(self):
        self._predictor = None
        self._loaded = False
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        try:
            from sam2.sam2_video_predictor import SAM2VideoPredictor

            print(f"[SAM2] Loading {self.MODEL_CFG} …")
            self._predictor = SAM2VideoPredictor.from_pretrained(
                self.MODEL_CFG, device=self._device,
            )
            self._loaded = True
            print("[SAM2] Ready.")
            return True
        except Exception as exc:
            print(f"[SAM2] Failed to load: {exc}")
            return False

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    # ------ frame extraction ------
    @staticmethod
    def extract_frames(
        video_path: str, output_dir: str, max_frames: int = 0,
    ) -> int:
        """Extract video frames as numbered JPEGs for SAM 2."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0
        count = 0
        while True:
            if 0 < max_frames <= count:
                break
            ok, bgr = cap.read()
            if not ok:
                break
            cv2.imwrite(str(out / f"{count:05d}.jpg"), bgr)
            count += 1
        cap.release()
        return count

    # ------ propagation ------
    def propagate_masks(
        self,
        frame_dir: str,
        ref_frame_idx: int,
        ref_boxes: Optional[List[List[float]]] = None,
        ref_points: Optional[List[List[int]]] = None,
        ref_labels: Optional[List[int]] = None,
        ref_masks: Optional[List[np.ndarray]] = None,
    ) -> Dict[int, List[np.ndarray]]:
        """Propagate segmentation from *ref_frame_idx* across all frames.

        Supply prompts via *ref_boxes*, *ref_points*+*ref_labels*, or
        *ref_masks*.  Returns ``{frame_idx: [mask, …]}`` for every frame.
        """
        if not self._ensure_loaded():
            return {}
        try:
            use_amp = self._device == "cuda"
            with torch.inference_mode(), torch.autocast(
                self._device, dtype=torch.bfloat16, enabled=use_amp,
            ):
                state = self._predictor.init_state(video_path=frame_dir)

                # Register prompts on the reference frame
                if ref_boxes:
                    for obj_id, box in enumerate(ref_boxes):
                        self._predictor.add_new_points_or_box(
                            inference_state=state,
                            frame_idx=ref_frame_idx,
                            obj_id=obj_id + 1,
                            box=np.array(box, dtype=np.float32),
                        )
                elif ref_points and ref_labels:
                    self._predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=ref_frame_idx,
                        obj_id=1,
                        points=np.array(ref_points, dtype=np.float32),
                        labels=np.array(ref_labels, dtype=np.int32),
                    )
                elif ref_masks:
                    for obj_id, mask in enumerate(ref_masks):
                        self._predictor.add_new_mask(
                            inference_state=state,
                            frame_idx=ref_frame_idx,
                            obj_id=obj_id + 1,
                            mask=mask.astype(np.float32),
                        )

                video_segments: Dict[int, List[np.ndarray]] = {}
                for out_idx, out_obj_ids, out_logits in self._predictor.propagate_in_video(state):
                    masks: List[np.ndarray] = []
                    for i in range(out_logits.shape[0]):
                        m = (out_logits[i] > 0.0).cpu().numpy().squeeze()
                        masks.append(m.astype(np.uint8))
                    video_segments[out_idx] = masks

                self._predictor.reset_state(state)
                return video_segments
        except Exception as exc:
            print(f"[SAM2] Propagation failed: {exc}")
            return {}


# ===================================================================
# 5. AIProcessor  (main orchestrator)
# ===================================================================
class AIProcessor:
    """Combines every component into high-level operations.

    Detection pipeline (voice/text guided):
      1. HITL point clicks (foreground / background) on reference frame
      2. MicroSAM point-prompted segmentation → precise masks
      3. SAM 2 propagates masks across the full video

    Baseline pipeline:
      MicroSAM automatic instance segmentation (no human guidance)
    """

    def __init__(self):
        print("=" * 60)
        print(" Voice-Guided Video Segmentation Pipeline")
        print(" Powered by MicroSAM (Nature Methods 2024)")
        print("=" * 60)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            name = torch.cuda.get_device_properties(0).name
            print(f" GPU : {name}")
        print(f" Device : {self.device}")
        print("=" * 60)

        self.voice = VoiceTranscriber()
        self.voice.llm_parser = LLMIntentParser()
        self.segmenter = MicroSAMSegmenter()
        self.hitl = HITLManager()
        self.sam2_video = SAM2VideoSegmenter()

        self._vid_cache: Dict[str, Dict] = {}
        self._tmp_dirs: List[str] = []  # temp dirs for frame extraction

    def cleanup(self) -> None:
        """Remove temporary frame-extraction directories."""
        for d in self._tmp_dirs:
            shutil.rmtree(d, ignore_errors=True)
        self._tmp_dirs.clear()

    # ---- video helpers ----
    def get_video_list(self) -> List[str]:
        if not VIDEOS_DIR.exists():
            return []
        exts = {".avi", ".mp4", ".mkv", ".mov", ".wmv"}
        # Search recursively — videos may be in subdirectories
        # De-duplicate: prefer .avi over .mp4 when both exist for same stem
        seen_stems: Dict[str, str] = {}
        for f in sorted(VIDEOS_DIR.rglob("*")):
            if f.suffix.lower() in exts and f.is_file():
                rel = str(f.relative_to(VIDEOS_DIR))
                stem_key = str(f.with_suffix("").relative_to(VIDEOS_DIR))
                if stem_key not in seen_stems:
                    seen_stems[stem_key] = rel
                elif f.suffix.lower() == ".avi":
                    seen_stems[stem_key] = rel
        return sorted(seen_stems.values())

    def get_video_path(self, name: str) -> str:
        return str(VIDEOS_DIR / name)

    def get_video_info(self, video_path: str) -> Dict:
        if video_path in self._vid_cache:
            return self._vid_cache[video_path]
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"error": f"Cannot open {video_path}"}
        info = {
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 1),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        }
        info["duration_s"] = round(
            info["total_frames"] / info["fps"] if info["fps"] else 0, 2
        )
        cap.release()
        self._vid_cache[video_path] = info
        return info

    def extract_frame(self, video_path: str, frame_idx: int = 0) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        cap.release()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None

    # ================================================================
    # Internal helpers
    # ================================================================

    @staticmethod
    def _masks_to_boxes(masks: List[np.ndarray]) -> List[List[float]]:
        """Extract bounding boxes from binary masks."""
        boxes: List[List[float]] = []
        for mask in masks:
            coords = np.argwhere(mask > 0)
            if len(coords) == 0:
                continue
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            boxes.append([float(x_min), float(y_min), float(x_max), float(y_max)])
        return boxes

    # ================================================================
    # Core segmentation methods
    # ================================================================
    def process_voice_guided(
        self,
        video_path: str,
        frame_idx: int,
        audio_input,
        points: Optional[List[List[int]]] = None,
        labels: Optional[List[int]] = None,
    ) -> Tuple[Optional[np.ndarray], str, str, str]:
        """Full voice-guided pipeline.

        Returns ``(overlay, transcribed_text, detail_info, sample_id)``.
        """
        frame = self.extract_frame(video_path, frame_idx)
        if frame is None:
            return None, "", "Could not extract frame.", ""

        # Transcribe
        text, vstatus = self.voice.transcribe(audio_input)
        if not text:
            return frame, "", f"Voice transcription issue: {vstatus}", ""

        if not points or not labels:
            return frame, text, "Error: Automated detection unavailable. Please click points on the frame (HITL).", ""

        # Extract prompts (LLM intent parsing with keyword fallback)
        prompts = self.voice.parse_voice(text)
        classes = prompts["object_classes"]
        spatial = prompts["spatial_region"]
        descriptors = prompts["descriptors"]

        video_name = Path(video_path).name
        vtype = classify_video(video_path)

        masks = self.segmenter.segment_with_points(frame, points, labels)
        # Multimodal scoring: voice + visual features score the results
        masks, scores = filter_masks_by_voice(
            masks, frame, prompts, video_type=vtype, threshold=0.0,
            voice_text=text, audio_input=audio_input,
        )
        boxes = self._masks_to_boxes(masks)
        det_method = f"HITL clicks ({len(points)}) → MicroSAM → voice scored"

        overlay = create_overlay(frame, masks, boxes, scores)

        # Stash raw audio so HITLManager can persist it for training
        self.hitl._pending_audio = audio_input
        sid = self.hitl.create_sample(
            video_path, frame_idx, frame, text, classes,
            boxes, scores, masks, mode="voice_guided",
        )
        for c in classes:
            self.hitl.update_prompt_stats(c, len(boxes), len(masks))

        info = (
            f"Voice: \"{text}\"\n"
            f"Classes: {classes}  |  Descriptors: {descriptors}\n"
            f"Spatial hint: {spatial or 'none'}\n"
            f"Method: {det_method}\n"
            f"Detections: {len(boxes)}  |  Masks: {len(masks)}\n"
            f"Sample: {sid}"
        )
        return overlay, text, info, sid

    def process_baseline(
        self,
        video_path: str,
        frame_idx: int,
    ) -> Tuple[Optional[np.ndarray], str, str]:
        """Baseline: MicroSAM automatic instance segmentation (no human guidance).

        Returns ``(overlay, info, sample_id)``.
        """
        frame = self.extract_frame(video_path, frame_idx)
        if frame is None:
            return None, "Could not extract frame.", ""

        masks, label_image = self.segmenter.auto_segment(frame)
        boxes = self._masks_to_boxes(masks)
        scores = [1.0] * len(masks)

        overlay = create_overlay(frame, masks, boxes, scores)

        sid = self.hitl.create_sample(
            video_path, frame_idx, frame, "", ["cell"],
            boxes, scores, masks, mode="baseline",
        )
        self.hitl.update_prompt_stats("cell", len(boxes), len(masks))

        info = (
            f"Baseline (MicroSAM auto-segmentation, no human guidance)\n"
            f"Instances found: {len(masks)}\n"
            f"Sample: {sid}"
        )
        return overlay, info, sid

    # ---- HITL refinement ----
    def refine_with_click(
        self,
        sample_id: str,
        point_x: int,
        point_y: int,
        is_positive: bool = True,
    ) -> Tuple[Optional[np.ndarray], str]:
        """Refine a sample with a click point.  Returns ``(overlay, status)``."""
        sample = self.hitl.get_sample(sample_id)
        if not sample:
            return None, f"Sample '{sample_id}' not found."

        sdir = self.hitl.samples_dir / sample_id
        frame_path = sdir / "frame.png"
        if not frame_path.exists():
            return None, "Frame file missing for this sample."

        frame_bgr = cv2.imread(str(frame_path))
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        label = 1 if is_positive else 0
        masks = self.segmenter.segment_with_points(
            frame_rgb, [[point_x, point_y]], [label]
        )
        if not masks:
            return frame_rgb, "MicroSAM returned no mask for this point."

        self.hitl.save_correction(
            sample_id,
            masks[0],
            correction_type="click_positive" if is_positive else "click_negative",
        )
        boxes = sample.get("boxes", [])
        overlay = create_overlay(frame_rgb, masks, boxes)

        cv2.imwrite(
            str(sdir / "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        )

        kind = "positive" if is_positive else "negative"
        return overlay, f"Refined with {kind} click at ({point_x}, {point_y})."

    # ---- voice-driven correction ----
    def refine_with_voice(
        self,
        sample_id: str,
        audio_input,
    ) -> Tuple[Optional[np.ndarray], str, Dict[str, Any]]:
        """Refine a sample using a spoken correction command.

        The expert speaks a natural-language correction (e.g., "too big",
        "include the cell to the right", "wrong object") which is
        transcribed and parsed into a mask-refinement action.

        This is a capability unique to voice: a single utterance like
        "expand the mask to the right" encodes both an operation (expand)
        and a spatial direction (right) — replacing what would be multiple
        clicks in a click-only interface.

        Returns ``(overlay, status_message, correction_info)``.
        """
        sample = self.hitl.get_sample(sample_id)
        if not sample:
            return None, f"Sample '{sample_id}' not found.", {}

        # Transcribe the voice command
        text, vstatus = self.voice.transcribe(audio_input)
        if not text:
            return None, f"Could not transcribe: {vstatus}", {}

        # Parse into a structured correction action
        correction = parse_voice_correction(text)
        action = correction["action"]

        sdir = self.hitl.samples_dir / sample_id
        frame_path = sdir / "frame.png"
        if not frame_path.exists():
            return None, "Frame file missing for this sample.", correction

        frame_bgr = cv2.imread(str(frame_path))
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if action == "none":
            return frame_rgb, (
                f"Could not parse correction from: \"{text}\". "
                f"Try: \"too big\", \"too small\", \"wrong object\", "
                f"\"include the cell to the right\"."
            ), correction

        if action == "accept":
            self.hitl.accept_sample(sample_id)
            boxes = sample.get("boxes", [])
            # Load existing masks for overlay
            mask_files = sorted(sdir.glob("mask_*.png"))
            masks = []
            for mf in mask_files:
                m = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    masks.append((m > 127).astype(np.uint8))
            overlay = create_overlay(frame_rgb, masks, boxes)
            return overlay, f"Voice: \"{text}\" → Accepted.", correction

        if action == "reject":
            self.hitl.reject_sample(sample_id, reason=text)
            return frame_rgb, f"Voice: \"{text}\" → Rejected.", correction

        # For erode/dilate/expand: load existing masks and apply correction
        mask_files = sorted(sdir.glob("mask_*.png"))
        if not mask_files:
            return frame_rgb, "No masks to correct.", correction

        corrected_masks: List[np.ndarray] = []
        for mf in mask_files:
            m = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            binary = (m > 127).astype(np.uint8)
            corrected = apply_mask_correction(
                binary, action, correction.get("direction"),
            )
            corrected_masks.append(corrected)
            # Save corrected mask back
            cv2.imwrite(str(mf), (corrected * 255).astype(np.uint8))

        self.hitl.save_correction(
            sample_id,
            corrected_masks[0] if corrected_masks else np.zeros((1, 1), dtype=np.uint8),
            correction_type=f"voice_{action}",
            voice_feedback=text,
        )

        boxes = sample.get("boxes", [])
        overlay = create_overlay(frame_rgb, corrected_masks, boxes)
        cv2.imwrite(
            str(sdir / "overlay.png"),
            cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
        )

        direction_str = f" ({correction['direction']})" if correction.get("direction") else ""
        return overlay, (
            f"Voice: \"{text}\" → {action}{direction_str}. "
            f"Corrected {len(corrected_masks)} mask(s)."
        ), correction

    def process_video_manual(
        self,
        video_path: str,
        frame_idx: int,
        points: List[List[int]],
        labels: List[int],
    ) -> Tuple[Optional[str], Optional[np.ndarray], str, str]:
        """Manual point-prompted video segmentation with SAM 2 propagation.

        Returns ``(video_path, ref_overlay, info, sample_id)``.
        """
        frame = self.extract_frame(video_path, frame_idx)
        if frame is None:
            return None, None, "Could not extract frame.", ""

        masks = self.segmenter.segment_with_points(frame, points, labels)
        boxes = self._masks_to_boxes(masks)
        scores = [1.0] * len(masks)
        ref_overlay = create_overlay(frame, masks, boxes, scores)

        # SAM 2 propagation
        vinfo = self.get_video_info(video_path)
        fps = vinfo.get("fps", 30)
        vid_out_path = None

        if self.sam2_video.available and masks:
            frame_dir, n_frames = self._extract_video_frames(video_path)
            video_segments: Dict[int, list] = {}
            if n_frames > 0:
                video_segments = self.sam2_video.propagate_masks(
                    frame_dir, frame_idx,
                    ref_masks=masks,
                )
                if video_segments:
                    out_file = str(
                        HITL_DIR / "video_outputs"
                        / f"manual_{int(time.time())}.mp4"
                    )
                    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
                    vid_out_path = self._create_output_video(
                        frame_dir, video_segments, out_file, fps,
                    )
            propagation = (
                f"SAM 2 propagation: {len(video_segments)} frames"
                if video_segments else "SAM 2 propagation failed"
            )
        else:
            propagation = "SAM 2 not available — single-frame only"

        sid = self.hitl.create_sample(
            video_path, frame_idx, frame, "", ["manual"],
            boxes, scores, masks, mode="manual_video",
        )
        self.hitl.update_prompt_stats("manual", len(boxes), len(masks))

        pos = sum(1 for l in labels if l == 1)
        neg = sum(1 for l in labels if l == 0)
        info_text = (
            f"Manual segmentation\n"
            f"Points: {len(points)} ({pos} foreground, {neg} background)\n"
            f"Masks: {len(masks)}\n"
            f"Video: {propagation}\n"
            f"Sample: {sid}"
        )
        return vid_out_path, ref_overlay, info_text, sid

    # ================================================================
    # Video segmentation (R-VOS) methods
    # ================================================================

    def _extract_video_frames(self, video_path: str) -> Tuple[str, int]:
        """Extract all frames to a temporary directory.

        Returns ``(frame_dir, num_frames)``.
        """
        tmp = tempfile.mkdtemp(prefix="vgseg_")
        self._tmp_dirs.append(tmp)
        n = SAM2VideoSegmenter.extract_frames(video_path, tmp)
        return tmp, n

    def _create_output_video(
        self,
        frame_dir: str,
        masks_dict: Dict[int, List[np.ndarray]],
        output_path: str,
        fps: float = 30.0,
    ) -> Optional[str]:
        """Render masks onto extracted frames and write an MP4 video."""
        frames = sorted(Path(frame_dir).glob("*.jpg"))
        if not frames:
            return None
        first = cv2.imread(str(frames[0]))
        h, w = first.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        for i, fp in enumerate(frames):
            bgr = cv2.imread(str(fp))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if i in masks_dict:
                masks = masks_dict[i]
                boxes = self._masks_to_boxes(masks)
                scores = [1.0] * len(masks)
                overlay = create_overlay(rgb, masks, boxes, scores)
                writer.write(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            else:
                writer.write(bgr)
        writer.release()
        return output_path

    # ---- voice-guided video segmentation (R-VOS) ----
    def process_video_voice_guided(
        self,
        video_path: str,
        frame_idx: int,
        audio_input,
        points: Optional[List[List[int]]] = None,
        labels: Optional[List[int]] = None,
    ) -> Tuple[Optional[str], Optional[np.ndarray], str, str, str]:
        """Full voice-guided Referring Video Object Segmentation.

        Voice is structurally required: the expert speaks what they
        observe (identifying stained bacteria vs artefacts) while
        clicking on the structures.  The spoken description provides
        semantic context that the model cannot infer from pixels alone.

        Pipeline:
          1. Whisper STT → transcription (semantic content)
          2. Lightweight confidence estimation on raw audio
          3. MicroSAM auto-segmentation (or point-prompted if provided)
          4. SAM 2 propagates masks across entire video

        Returns ``(video_path, ref_overlay, text, info, sample_id)``.
        """
        frame = self.extract_frame(video_path, frame_idx)
        if frame is None:
            return None, None, "", "Could not extract frame.", ""

        # 1. Transcribe — the semantic content is what matters
        text, vstatus = self.voice.transcribe(audio_input)
        if not text:
            return None, frame, "", f"Transcription issue: {vstatus}", ""

        # 2. Lightweight confidence estimation (supplementary)
        prosody = VoiceConfidenceAnalyser.analyse(audio_input, text)

        # Video classification for context
        video_name = Path(video_path).name
        vtype = classify_video(video_path)

        prompts = self.voice.parse_voice(text)
        classes = prompts["object_classes"]
        spatial = prompts["spatial_region"]
        descriptors = prompts["descriptors"]

        # LLM determined nothing to segment
        if prompts.get("action") == "nothing":
            info = f'Heard: "{text}" — LLM: no targets present.'
            return None, frame, text, info, ""

        # 3. Segmentation – point-prompted or automatic
        if points and labels:
            masks = self.segmenter.segment_with_points(frame, points, labels)
            seg_method = f"HITL clicks ({len(points)}) → MicroSAM"
            # Point-prompted: user already selected targets, score only
            masks, scores = filter_masks_by_voice(
                masks, frame, prompts, video_type=vtype, threshold=0.0,
                voice_text=text, audio_input=audio_input,
            )
        else:
            masks, _ = self.segmenter.auto_segment(frame)
            n_before = len(masks)
            # Voice filtering: this is where voice is structurally
            # required — the spoken description selects which of the
            # auto-detected candidates are genuine targets vs artefacts
            masks, scores = filter_masks_by_voice(
                masks, frame, prompts, video_type=vtype, threshold=0.25,
                voice_text=text, audio_input=audio_input,
            )
            seg_method = (
                f"MicroSAM auto ({n_before} candidates) → "
                f"voice filter → {len(masks)} targets"
            )

        boxes = self._masks_to_boxes(masks)

        ref_overlay = create_overlay(frame, masks, boxes, scores)

        # 4. SAM 2 propagation across the full video
        info = self.get_video_info(video_path)
        fps = info.get("fps", 30)
        vid_out_path = None

        if self.sam2_video.available and masks:
            frame_dir, n_frames = self._extract_video_frames(video_path)
            video_segments: Dict[int, list] = {}
            if n_frames > 0:
                video_segments = self.sam2_video.propagate_masks(
                    frame_dir, frame_idx,
                    ref_masks=masks,
                )
                if video_segments:
                    out_file = str(
                        HITL_DIR / "video_outputs"
                        / f"voice_{int(time.time())}.mp4"
                    )
                    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
                    vid_out_path = self._create_output_video(
                        frame_dir, video_segments, out_file, fps,
                    )
            propagation = (
                f"SAM 2 propagation: {len(video_segments)} frames"
                if video_segments else "SAM 2 propagation failed"
            )
        else:
            propagation = "SAM 2 not available — single-frame only"

        # Record sample with voice confidence metadata
        sid = self.hitl.create_sample(
            video_path, frame_idx, frame, text, classes,
            boxes, scores, masks, mode="voice_guided_video",
            voice_confidence=prosody,
        )
        for c in classes:
            self.hitl.update_prompt_stats(c, len(boxes), len(masks))

        info_text = (
            f"Sample type: {vtype}\n"
            f"Voice: \"{text}\"\n"
            f"Classes: {classes}  |  Descriptors: {descriptors}\n"
            f"Spatial hint: {spatial or 'none'}\n"
            f"Grounding: {seg_method}\n"
            f"Detections: {len(boxes)}  |  Masks: {len(masks)}\n"
            f"Voice confidence: {prosody['confidence']:.0%}\n"
            f"Video: {propagation}\n"
            f"Sample: {sid}"
        )
        return vid_out_path, ref_overlay, text, info_text, sid

    # ---- text-guided video segmentation (R-VOS) ----
    def process_video_text_guided(
        self,
        video_path: str,
        frame_idx: int,
        text_prompt: str,
        points: Optional[List[List[int]]] = None,
        labels: Optional[List[int]] = None,
    ) -> Tuple[Optional[str], Optional[np.ndarray], str, str]:
        """Text-guided Referring Video Object Segmentation.

        Returns ``(video_path, ref_overlay, info, sample_id)``.
        """
        frame = self.extract_frame(video_path, frame_idx)
        if frame is None:
            return None, None, "Could not extract frame.", ""

        prompts = self.voice.parse_voice(text_prompt)
        classes = prompts["object_classes"]
        spatial = prompts["spatial_region"]

        video_name = Path(video_path).name
        vtype = classify_video(video_path)

        # Segmentation – point-prompted or automatic
        if points and labels:
            masks = self.segmenter.segment_with_points(frame, points, labels)
            seg_method = f"HITL clicks ({len(points)}) → MicroSAM"
            masks, scores = filter_masks_by_voice(
                masks, frame, prompts, video_type=vtype, threshold=0.0,
                voice_text=text_prompt,
            )
        else:
            masks, _ = self.segmenter.auto_segment(frame)
            n_before = len(masks)
            masks, scores = filter_masks_by_voice(
                masks, frame, prompts, video_type=vtype, threshold=0.25,
                voice_text=text_prompt,
            )
            seg_method = (
                f"MicroSAM auto ({n_before} candidates) → "
                f"text filter → {len(masks)} targets"
            )

        boxes = self._masks_to_boxes(masks)

        ref_overlay = create_overlay(frame, masks, boxes, scores)

        # SAM 2 propagation
        info = self.get_video_info(video_path)
        fps = info.get("fps", 30)
        vid_out_path = None

        if self.sam2_video.available and masks:
            frame_dir, n_frames = self._extract_video_frames(video_path)
            video_segments: Dict[int, list] = {}
            if n_frames > 0:
                video_segments = self.sam2_video.propagate_masks(
                    frame_dir, frame_idx,
                    ref_masks=masks,
                )
                if video_segments:
                    out_file = str(
                        HITL_DIR / "video_outputs"
                        / f"text_{int(time.time())}.mp4"
                    )
                    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
                    vid_out_path = self._create_output_video(
                        frame_dir, video_segments, out_file, fps,
                    )
            propagation = (
                f"SAM 2 propagation: {len(video_segments)} frames"
                if video_segments else "SAM 2 propagation failed"
            )
        else:
            propagation = "SAM 2 not available — single-frame only"

        sid = self.hitl.create_sample(
            video_path, frame_idx, frame, text_prompt, classes,
            boxes, scores, masks, mode="text_guided_video",
        )
        for c in classes:
            self.hitl.update_prompt_stats(c, len(boxes), len(masks))

        info_text = (
            f"Text: \"{text_prompt}\"\n"
            f"Classes: {classes}\n"
            f"Grounding: {seg_method}\n"
            f"Detections: {len(boxes)}  |  Masks: {len(masks)}\n"
            f"Video: {propagation}\n"
            f"Sample: {sid}"
        )
        return vid_out_path, ref_overlay, info_text, sid

    # ---- baseline video segmentation ----
    def process_video_baseline(
        self,
        video_path: str,
        frame_idx: int,
    ) -> Tuple[Optional[str], Optional[np.ndarray], str, str]:
        """Baseline: auto-segment each frame independently (no guidance).

        Returns ``(video_path, ref_overlay, info, sample_id)``.
        """
        frame = self.extract_frame(video_path, frame_idx)
        if frame is None:
            return None, None, "Could not extract frame.", ""

        masks, label_image = self.segmenter.auto_segment(frame)
        boxes = self._masks_to_boxes(masks)
        scores = [1.0] * len(masks)
        ref_overlay = create_overlay(frame, masks, boxes, scores)

        # SAM 2 propagation from the auto masks
        info = self.get_video_info(video_path)
        fps = info.get("fps", 30)
        vid_out_path = None

        if self.sam2_video.available and masks:
            frame_dir, n_frames = self._extract_video_frames(video_path)
            video_segments: Dict[int, list] = {}
            if n_frames > 0:
                video_segments = self.sam2_video.propagate_masks(
                    frame_dir, frame_idx, ref_masks=masks,
                )
                if video_segments:
                    out_file = str(
                        HITL_DIR / "video_outputs"
                        / f"baseline_{int(time.time())}.mp4"
                    )
                    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
                    vid_out_path = self._create_output_video(
                        frame_dir, video_segments, out_file, fps,
                    )
            propagation = (
                f"SAM 2 propagation: {len(video_segments)} frames"
                if video_segments else "SAM 2 propagation failed"
            )
        else:
            propagation = "SAM 2 not available — single-frame only"

        sid = self.hitl.create_sample(
            video_path, frame_idx, frame, "", ["cell"],
            boxes, scores, masks, mode="baseline_video",
        )
        self.hitl.update_prompt_stats("cell", len(boxes), len(masks))

        info_text = (
            f"Baseline (MicroSAM auto → SAM 2 propagation)\n"
            f"Instances: {len(masks)}\n"
            f"Video: {propagation}\n"
            f"Sample: {sid}"
        )
        return vid_out_path, ref_overlay, info_text, sid


