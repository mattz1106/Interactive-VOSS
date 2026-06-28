# Voice-Guided Video Segmentation

**Enhancing Computer Vision Through Human Interaction** — 4th Year Dissertation Project

## Overview

A Human-in-the-Loop (HITL) voice-guided pipeline for zero-shot Referring Video Object Segmentation on lifetime-fluorescence microscopy. Domain experts speak descriptions of target structures and click on a reference frame; the system transcribes the speech (Whisper), parses intent (SmolLM2-1.7B), segments the reference frame (MicroSAM), and propagates masks temporally across all video frames (SAM 2).

The pipeline is evaluated on 19 videos (17 lifetime-fluorescence + 2 external confocal) with 83 model-free ground truth frames across 9 experiments.

### Pipeline

```
Voice Input → Whisper STT → LLM Intent Parser (SmolLM2-1.7B)
                                      ↓
                            Structured prompt (action, objects, spatial, descriptors)
                                      ↓
                         Expert Clicks → Point prompts + spatial-hint box
                                      ↓
                         MicroSAM (vit_b_lm): segment reference frame
                                      ↓
                         Voice-guided mask filtering (spatial/intensity/morphology)
                                      ↓
                         SAM 2 (Hiera-Tiny): propagate masks across all frames
                                      ↓
                         HITL Review: correct via clicks or voice commands, re-propagate
```

### Key Components

| Component | Model | Role |
|-----------|-------|------|
| Voice Transcription | Whisper (base, 74M params) | Speech → text |
| Intent Parsing | SmolLM2-1.7B-Instruct | Structured prompt extraction with negation/exclusion handling |
| Frame Segmentation | MicroSAM vit_b_lm | Microscopy-tuned SAM for point-prompted and automatic segmentation |
| Video Propagation | SAM 2 (Hiera-Tiny) | Temporal dense mask propagation across all frames |
| Voice Confidence | Signal processing | Speech rate, pause ratio, filler-word detection for active learning |
| HITL Manager | Custom | Sample tracking, correction logging, active learning priority |
| Evaluation | Custom | J&F score, temporal consistency, bootstrap CIs, significance tests |

### Application Tabs

**Tab 1 — Segmentation:** Voice/text-guided segmentation with HITL point-click refinement, voice correction commands, and accept/reject workflow.

**Tab 2 — Ground Truth:** Manual ground truth creation via point-click detection, brush-based refinement, and save.

## Project Structure

```
app.py                              # Gradio web interface
generate_gt.py                      # Model-free GT annotation tool (OpenCV)
src/
  core/processor.py                 # Pipeline: Whisper, LLM parser, MicroSAM, SAM 2, HITL
  evaluation/evaluation.py          # Metrics (IoU, Dice, J&F, WER, bootstrap CIs)
  experiments/
    run_experiments.py              # Automated experiments (E1–E11)
    self_evaluation.py              # Self-evaluation benchmarks (B13–B16)
    failure_analysis.py             # Worst-frame diagnostics
    finetune_microsam.py            # HITL→fine-tuning feedback loop
  outputs/generate_outputs.py       # LaTeX tables + matplotlib figures
report/                             # Dissertation LaTeX source
results/                            # Experiment outputs (JSON, CSV, tables, figures)
hitl_data/                          # HITL samples, sessions, ground truth
videos/                             # Input microscopy videos (.pkl)
```

## Prerequisites

- **Conda** (Miniconda or Anaconda)
- **Python 3.12**
- **NVIDIA GPU** with CUDA drivers
- **FFmpeg** (for video conversion in browser)

## Installation

```bash
# 1. Create conda env with MicroSAM and its native dependencies
conda create -n diss python=3.12 micro_sam -c conda-forge -y

# 2. Activate and install remaining pip packages
conda activate diss
pip install -r requirements.txt
```

## Reproducing Results

### Stage 1: Ground Truth Annotation

```bash
# Create model-free ground truth masks (polygon + brush drawing in OpenCV)
python generate_gt.py --frames-per-video 5
```

Output: `hitl_data/ground_truth/`

### Stage 2: Automated Experiments

```bash
python -m src.experiments.run_experiments --benchmarks 1,3,4,5,7,8,9,10,11
```

| Experiment | Description | Requires |
|------------|-------------|----------|
| E1  | Baseline vs ground truth (J&F) | Ground truth masks |
| E3  | Temporal propagation consistency | Videos |
| E4  | Component ablation (full_auto, no_microsam, voice_filtered) | Ground truth masks |
| E5  | Per-component timing profiling | Videos |
| E7  | Prompt extraction accuracy (10 test cases) | None |
| E8  | Voice correction command parsing (8 test cases) | None |
| E9  | Failure analysis on 10 worst frames | Ground truth masks |
| E10 | Cross-domain validation (LIVECell) | Synthetic images |
| E11 | Voice correction mask quality (erode/dilate/expand) | Ground truth masks |

Output: `results/experiment_results.json`, `results/frame_results.csv`, `results/video_results.csv`

### Stage 3: Interactive HITL Sessions

```bash
# Launch the application
python app.py
# Open http://127.0.0.1:7860
# Record click-only and click+voice sessions on videos with ground truth
# Sessions are saved to hitl_data/sessions/

# Run session-dependent experiments
python -m src.experiments.run_experiments --benchmarks 2,13,14
```

### Stage 4: Self-Evaluation

```bash
# Whisper domain-term WER + intra-rater reliability
python -m src.experiments.self_evaluation --benchmarks 13,14
```

Output: `results/self_evaluation/self_evaluation_results.json`

### Stage 5: Fine-Tuning Feedback Loop

```bash
python -m src.experiments.finetune_microsam
```

Output: `results/finetune/finetune_results.json`

### Stage 6: Generate Tables and Figures

```bash
python -m src.outputs.generate_outputs
```

Output: `results/tables/*.tex`, `results/figures/*.{pdf,png}`

### Stage 7: Compile Report

```bash
cd report
pdflatex report.tex
bibtex report
pdflatex report.tex
pdflatex report.tex
```

## Usage

```bash
python app.py
```

Open http://127.0.0.1:7860 in your browser.

1. Select a video and reference frame
2. Record a voice description or type a text prompt
3. Click on target structures to provide spatial prompts
4. Review segmentation, correct via clicks or voice commands ("too big", "too small", "expand right")
5. Accept/reject and propagate to video
