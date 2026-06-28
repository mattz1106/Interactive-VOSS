"""
generate_outputs.py – Generate Research Outputs for the Dissertation
=====================================================================

Reads results/experiment_results.json (produced by run_experiments.py)
and generates:

  1. LaTeX tables   → results/tables/
  2. Matplotlib plots → results/figures/
  3. Side-by-side frame comparison images → results/comparisons/

All outputs are ready to \\input{} or \\includegraphics{} in report.tex.

Usage
-----
  python generate_outputs.py [--results results/experiment_results.json]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.core.processor import AIProcessor, create_overlay
from src import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
COMP_DIR = RESULTS_DIR / "comparisons"


def _tex_escape(s: str) -> str:
    """Escape special LaTeX characters."""
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("_", r"\_")
    s = s.replace("%", r"\%")
    s = s.replace("&", r"\&")
    s = s.replace("#", r"\#")
    return s


def _save_fig(fig, name: str) -> None:
    """Save a figure as both PDF and PNG."""
    fig.tight_layout()
    fig.savefig(str(FIGURES_DIR / f"{name}.pdf"), dpi=150)
    fig.savefig(str(FIGURES_DIR / f"{name}.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved figures/{name}.{{pdf,png}}")


# ======================================================================
# 1. LaTeX Tables
# ======================================================================

def generate_frame_metrics_table(frame_results: List[Dict]) -> str:
    """Table: Per-frame segmentation metrics aggregated across all videos."""
    ious = np.array([r["cross_iou"] for r in frame_results])
    dices = np.array([r["cross_dice"] for r in frame_results])
    js = np.array([r["cross_J"] for r in frame_results])
    jfs = np.array([r["cross_JF"] for r in frame_results])
    b_inst = np.array([r["baseline_instances"] for r in frame_results])
    p_inst = np.array([r["prompted_instances"] for r in frame_results])

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Per-frame segmentation metrics across all videos (mean $\pm$ std). "
        r"Cross-mode metrics compare point-prompted output against the automatic baseline.}",
        r"  \label{tab:frame_metrics}",
        r"  \begin{tabular}{l r}",
        r"    \toprule",
        r"    Metric & Value \\",
        r"    \midrule",
        f"    Frames Evaluated & {len(frame_results)} \\\\",
        f"    Baseline Instances & {b_inst.mean():.1f}$\\pm${b_inst.std():.1f} \\\\",
        f"    Prompted Instances & {p_inst.mean():.1f}$\\pm${p_inst.std():.1f} \\\\",
        r"    \midrule",
        f"    Cross-mode IoU & {ious.mean():.3f}$\\pm${ious.std():.3f} \\\\",
        f"    Cross-mode Dice & {dices.mean():.3f}$\\pm${dices.std():.3f} \\\\",
        f"    $\\mathcal{{J}}$ & {js.mean():.3f}$\\pm${js.std():.3f} \\\\",
        f"    $\\mathcal{{J\\&F}}$ & {jfs.mean():.3f}$\\pm${jfs.std():.3f} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def generate_per_video_table(frame_results: List[Dict]) -> str:
    """Table: Metrics broken down by video."""
    by_video: Dict[str, List[Dict]] = {}
    for r in frame_results:
        by_video.setdefault(r["video"], []).append(r)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Per-video segmentation metrics (mean $\pm$ std across sampled frames).}",
        r"  \label{tab:per_video_metrics}",
        r"  \begin{tabular}{l r r r r r}",
        r"    \toprule",
        r"    Video & Type & Frames & IoU & Dice & $\mathcal{J\&F}$ \\",
        r"    \midrule",
    ]

    for vname, rows in sorted(by_video.items()):
        short = vname[:30] + "..." if len(vname) > 30 else vname
        short = _tex_escape(short)
        vtype = rows[0].get("video_type", "unknown")
        iou = np.array([r["cross_iou"] for r in rows])
        dice = np.array([r["cross_dice"] for r in rows])
        jf = np.array([r["cross_JF"] for r in rows])
        lines.append(
            f"    {short} & {vtype} & {len(rows)} & "
            f"{iou.mean():.3f}$\\pm${iou.std():.3f} & "
            f"{dice.mean():.3f}$\\pm${dice.std():.3f} & "
            f"{jf.mean():.3f}$\\pm${jf.std():.3f} \\\\"
        )

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_video_tc_table(video_results: List[Dict]) -> str:
    """Table: Temporal consistency per video (baseline vs prompted)."""
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Temporal consistency ($\overline{\text{TC}}$) of mask propagation. "
        r"Higher values indicate smoother segmentation across consecutive frames.}",
        r"  \label{tab:temporal_consistency}",
        r"  \begin{tabular}{l r r r}",
        r"    \toprule",
        r"    Video & Baseline $\overline{\text{TC}}$ & Prompted $\overline{\text{TC}}$ & $\Delta$TC \\",
        r"    \midrule",
    ]

    b_tcs, g_tcs = [], []
    for vr in video_results:
        if "error" in vr:
            continue
        vname = vr["video"]
        short = vname[:35] + "..." if len(vname) > 35 else vname
        short = _tex_escape(short)

        b_tc = vr.get("baseline_tc_mean", 0)
        g_tc = vr.get("prompted_tc_mean", 0)
        delta = g_tc - b_tc
        b_tcs.append(b_tc)
        g_tcs.append(g_tc)

        lines.append(
            f"    {short} & {b_tc:.3f} & {g_tc:.3f} & {delta:+.3f} \\\\"
        )

    if b_tcs:
        lines.append(r"    \midrule")
        lines.append(
            f"    \\textbf{{Mean}} & "
            f"\\textbf{{{np.mean(b_tcs):.3f}}} & "
            f"\\textbf{{{np.mean(g_tcs):.3f}}} & "
            f"\\textbf{{{np.mean(g_tcs) - np.mean(b_tcs):+.3f}}} \\\\"
        )

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_ablation_table(ablation_results: List[Dict]) -> str:
    """Table: Ablation study results."""
    if not ablation_results:
        return "% No ablation data available."

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Component ablation study. Each condition is evaluated against "
        r"model-free ground truth across all annotated frames.}",
        r"  \label{tab:ablation}",
        r"  \begin{tabular}{l r r r}",
        r"    \toprule",
        r"    Configuration & Frames & $\mathcal{J\!\&\!F}$ Mean & Std \\",
        r"    \midrule",
    ]

    config_labels = {
        "full_auto": "Full Auto Pipeline",
        "no_microsam": "Without MicroSAM (SAM~2 only)",
        "voice_filtered": "Auto + Voice Filtering",
    }

    for r in ablation_results:
        label = config_labels.get(r["config"], _tex_escape(r["config"]))
        lines.append(
            f"    {label} & {r['n']} & "
            f"{r['jf_mean']:.3f} & {r['jf_std']:.3f} \\\\"
        )

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_timing_table(timing_results: List[Dict]) -> str:
    """Table: Per-component latency summary."""
    if not timing_results:
        return "% No timing data available."

    auto = np.array([r["microsam_auto_s"] for r in timing_results])
    point = np.array([r["microsam_point_s"] for r in timing_results])
    extract = np.array([r["prompt_extraction_s"] for r in timing_results])

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Per-component latency across all videos "
        r"(mean $\pm$ std in seconds). Prompt extraction is averaged over 100 calls.}",
        r"  \label{tab:timing}",
        r"  \begin{tabular}{l r}",
        r"    \toprule",
        r"    Component & Latency (s) \\",
        r"    \midrule",
        f"    MicroSAM auto-segment & {auto.mean():.3f}$\\pm${auto.std():.3f} \\\\",
        f"    MicroSAM point-prompted & {point.mean():.3f}$\\pm${point.std():.3f} \\\\",
        f"    Prompt extraction (CPU) & {extract.mean():.6f}$\\pm${extract.std():.6f} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def generate_ecoli_vs_control_table(ecoli_vs_control: Dict) -> str:
    """Table: E. coli vs control video analysis."""
    if not ecoli_vs_control:
        return "% No E. coli vs control data available."

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Segmentation performance on E.\ coli vs.\ control (unstained) videos.}",
        r"  \label{tab:ecoli_vs_control}",
        r"  \begin{tabular}{l r r r r r r}",
        r"    \toprule",
        r"    Type & Videos & Frames & IoU & $\mathcal{J\&F}$ & Brightness & Contrast \\",
        r"    \midrule",
    ]

    for vtype in ["ecoli", "control"]:
        s = ecoli_vs_control.get(vtype, {})
        if not s or s.get("n_frames", 0) == 0:
            continue
        label = "E.\\ coli" if vtype == "ecoli" else "Control"
        lines.append(
            f"    {label} & "
            f"{s['n_videos']} & {s['n_frames']} & "
            f"{s['mean_iou']:.3f}$\\pm${s['std_iou']:.3f} & "
            f"{s['mean_jf']:.3f} & "
            f"{s['mean_brightness']:.1f} & "
            f"{s['mean_contrast']:.1f} \\\\"
        )

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_prompt_extraction_table(prompt_data: Dict) -> str:
    """Table: Prompt extraction accuracy with per-test detail."""
    if not prompt_data:
        return "% No prompt extraction data available."

    details = prompt_data.get("details", [])
    total = prompt_data.get("total", len(details))
    class_acc = prompt_data.get("class_accuracy", 0)

    # Compute spatial detection rate from details
    n_spatial = sum(1 for d in details if d.get("extracted", {}).get("spatial_region") is not None)

    # Compute match method distribution
    methods = {}
    for d in details:
        m = d.get("extracted", {}).get("match_method", "unknown")
        methods[m] = methods.get(m, 0) + 1

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Prompt extraction accuracy. Class extraction measures whether "
        r"all expected biological terms are found in the parsed output. Spatial detection "
        r"indicates whether a spatial region was identified from directional language.}",
        r"  \label{tab:prompt_extraction}",
        r"  \begin{tabular}{l r}",
        r"    \toprule",
        r"    Metric & Result \\",
        r"    \midrule",
        f"    Class Extraction Accuracy & {class_acc * 100:.1f}\\% \\\\",
        f"    Spatial Region Detected & {n_spatial}/{total} \\\\",
    ]

    # Show match method distribution if available
    for method, count in sorted(methods.items()):
        lines.append(f"    \\quad {method.capitalize()} match & {count}/{total} \\\\")

    lines += [
        r"    \midrule",
        f"    Total Test Cases & {total} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def generate_voice_correction_table(voice_data: Dict) -> str:
    """Table: Voice correction parsing accuracy with per-test detail."""
    if not voice_data:
        return "% No voice correction data available."

    details = voice_data.get("details", [])
    total = voice_data.get("total", len(details))
    action_acc = voice_data.get("action_accuracy", 0)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Voice correction command parsing accuracy. Each test maps a "
        r"natural-language voice command to an internal segmentation action.}",
        r"  \label{tab:voice_correction}",
    ]

    if details:
        lines += [
            r"  \begin{tabular}{l l l c}",
            r"    \toprule",
            r"    Voice Command & Expected & Parsed & Correct \\",
            r"    \midrule",
        ]
        for d in details:
            inp = d.get("input", "")
            expected = d.get("expected_action", "")
            parsed = d.get("parsed_action", "")
            match = d.get("match", False)
            tick = r"\checkmark" if match else r"$\times$"
            lines.append(f"    {inp} & {expected} & {parsed} & {tick} \\\\")
        lines += [
            r"    \midrule",
            f"    \\multicolumn{{3}}{{l}}{{Overall Accuracy}} & {action_acc * 100:.1f}\\% \\\\",
            r"    \bottomrule",
            r"  \end{tabular}",
        ]
    else:
        lines += [
            r"  \begin{tabular}{l r}",
            r"    \toprule",
            r"    Metric & Result \\",
            r"    \midrule",
            f"    Action Classification Accuracy & {action_acc * 100:.1f}\\% \\\\",
            r"    \midrule",
            f"    Total Test Cases & {total} \\\\",
            r"    \bottomrule",
            r"  \end{tabular}",
        ]

    lines.append(r"\end{table}")
    return "\n".join(lines)


def generate_hitl_table(hitl_analysis: Dict) -> str:
    """Table: HITL correction rate analysis by mode."""
    corr = hitl_analysis.get("correction_analysis", {})
    if not corr:
        return "% No HITL data available for table generation."

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Human-in-the-Loop correction analysis by segmentation mode. "
        r"Lower correction rates indicate less human effort required.}",
        r"  \label{tab:hitl_corrections}",
        r"  \begin{tabular}{l r r r r r}",
        r"    \toprule",
        r"    Mode & Samples & Verified & Corrected & Correction Rate & Acceptance Rate \\",
        r"    \midrule",
    ]

    for mode, data in sorted(corr.items()):
        mode_display = _tex_escape(mode)
        lines.append(
            f"    {mode_display} & "
            f"{data['total_samples']} & "
            f"{data['verified']} & "
            f"{data['corrected']} & "
            f"{data['correction_rate']:.2f} & "
            f"{data['acceptance_rate']:.2f} \\\\"
        )

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_statistical_summary_table(stats: Dict) -> str:
    """Table: Statistical significance tests and confidence intervals."""
    if not stats:
        return "% No statistical test data available."

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Statistical analysis: bootstrap 95\% confidence intervals "
        r"and hypothesis tests ($\alpha=0.05$).}",
        r"  \label{tab:statistical_tests}",
        r"  \begin{tabular}{l r r r}",
        r"    \toprule",
        r"    Metric & Mean & 95\% CI & $n$ \\",
        r"    \midrule",
    ]

    for key, label in [
        ("frame_iou_ci", "Cross-mode IoU"),
        ("frame_dice_ci", "Cross-mode Dice"),
        ("frame_jf_ci", r"$\mathcal{J\&F}$"),
    ]:
        ci = stats.get(key, {})
        if ci:
            lines.append(
                f"    {label} & {ci['mean']:.3f} & "
                f"[{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}] & "
                f"{stats.get('frame_n', 'N/A')} \\\\"
            )

    # Per-type CIs
    for vtype in ["ecoli", "control"]:
        ci = stats.get(f"{vtype}_jf_ci", {})
        if ci:
            n = stats.get(f"{vtype}_n", "N/A")
            label = "E.\\ coli" if vtype == "ecoli" else "Control"
            lines.append(
                f"    {label} $\\mathcal{{J\\&F}}$ & "
                f"{ci['mean']:.3f} & "
                f"[{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}] & {n} \\\\"
            )

    lines.append(r"    \midrule")
    lines.append(r"    \multicolumn{4}{l}{\textit{Hypothesis Tests}} \\")
    lines.append(r"    \midrule")

    # E. coli vs control
    sc = stats.get("ecoli_vs_control_test", {})
    if sc:
        sig = "Yes" if sc.get("significant") else "No"
        p_val = sc.get('p_value', 'N/A')
        eff = sc.get('effect_size', 'N/A')
        p_str = f"{p_val:.4f}" if isinstance(p_val, (int, float)) else str(p_val)
        e_str = f"{eff:.3f}" if isinstance(eff, (int, float)) else str(eff)
        lines.append(
            f"    E.\\ coli vs.\\ Control (Mann-Whitney U) & "
            f"$p={p_str}$ & "
            f"$d={e_str}$ & {sig} \\\\"
        )

    # TC test
    tc = stats.get("tc_baseline_vs_prompted", {})
    if tc:
        sig = "Yes" if tc.get("significant") else "No"
        p_val = tc.get('p_value', 'N/A')
        eff = tc.get('effect_size', 'N/A')
        p_str = f"{p_val:.4f}" if isinstance(p_val, (int, float)) else str(p_val)
        e_str = f"{eff:.3f}" if isinstance(eff, (int, float)) else str(eff)
        lines.append(
            f"    TC Baseline vs.\\ Prompted (Wilcoxon) & "
            f"$p={p_str}$ & "
            f"$d={e_str}$ & {sig} \\\\"
        )

    # Correlations
    lines.append(r"    \midrule")
    lines.append(r"    \multicolumn{4}{l}{\textit{Pearson Correlations with IoU}} \\")
    lines.append(r"    \midrule")
    for key, label in [
        ("brightness_iou_correlation", "Brightness"),
        ("contrast_iou_correlation", "Contrast"),
        ("edge_density_iou_correlation", "Edge Density"),
    ]:
        c = stats.get(key, {})
        if c:
            lines.append(
                f"    {label} & $r={c['r']:.3f}$ & $p={c['p']:.4f}$ & -- \\\\"
            )

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ======================================================================
# 2. Matplotlib / Seaborn Plots
# ======================================================================

def plot_iou_by_video(frame_results: List[Dict]) -> None:
    """Bar chart: mean cross-mode IoU per video, coloured by video type."""
    by_video: Dict[str, List[Dict]] = {}
    for r in frame_results:
        by_video.setdefault(r["video"][:25], []).append(r)

    videos = sorted(by_video.keys())
    means = [np.mean([r["cross_iou"] for r in by_video[v]]) for v in videos]
    stds = [np.std([r["cross_iou"] for r in by_video[v]]) for v in videos]
    vtypes = [by_video[v][0].get("video_type", "unknown") for v in videos]
    colours = ["#4c72b0" if t == "ecoli" else "#dd8452" if t == "control" else "#999999"
               for t in vtypes]

    fig, ax = plt.subplots(figsize=(max(8, len(videos) * 0.8), 5))
    x = np.arange(len(videos))
    ax.bar(x, means, yerr=stds, capsize=3, color=colours)
    ax.set_xticks(x)
    ax.set_xticklabels(videos, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Cross-mode IoU")
    ax.set_title("Cross-mode IoU per Video")
    ax.set_ylim(0, 1)

    # Legend
    from matplotlib.patches import Patch
    legend_items = [Patch(facecolor="#4c72b0", label="E. coli"),
                    Patch(facecolor="#dd8452", label="Control")]
    ax.legend(handles=legend_items, fontsize=8)
    _save_fig(fig, "iou_by_video")


def plot_jf_by_video(frame_results: List[Dict]) -> None:
    """Bar chart: mean J&F per video."""
    by_video: Dict[str, List[Dict]] = {}
    for r in frame_results:
        by_video.setdefault(r["video"][:25], []).append(r)

    videos = sorted(by_video.keys())
    means = [np.mean([r["cross_JF"] for r in by_video[v]]) for v in videos]
    stds = [np.std([r["cross_JF"] for r in by_video[v]]) for v in videos]

    fig, ax = plt.subplots(figsize=(max(8, len(videos) * 0.8), 5))
    x = np.arange(len(videos))
    ax.bar(x, means, yerr=stds, capsize=3, color=sns.color_palette("muted"))
    ax.set_xticks(x)
    ax.set_xticklabels(videos, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("J&F")
    ax.set_title("Cross-mode J&F by Video")
    ax.set_ylim(0, 1)
    _save_fig(fig, "jf_by_video")


def plot_instances_comparison(frame_results: List[Dict]) -> None:
    """Scatter plot: baseline instance count vs. prompted instance count."""
    b = [r["baseline_instances"] for r in frame_results]
    g = [r["prompted_instances"] for r in frame_results]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(b, g, alpha=0.5, s=20, color=sns.color_palette("muted")[0])
    mx = max(max(b, default=1), max(g, default=1)) + 1
    ax.plot([0, mx], [0, mx], "k--", alpha=0.3, label="y = x")
    ax.set_xlabel("Baseline Instance Count")
    ax.set_ylabel("Prompted Instance Count")
    ax.set_title("Instance Counts: Baseline vs. Prompted")
    ax.legend()
    _save_fig(fig, "instance_scatter")


def plot_iou_over_frames(frame_results: List[Dict]) -> None:
    """Line plot: IoU across frames for each video."""
    by_video: Dict[str, List] = {}
    for r in frame_results:
        by_video.setdefault(r["video"][:25], []).append(
            (r["frame_idx"], r["cross_iou"])
        )

    fig, ax = plt.subplots(figsize=(8, 4))
    colours = sns.color_palette("husl", len(by_video))

    for (vname, pts), colour in zip(sorted(by_video.items()), colours):
        pts.sort()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker=".", markersize=3, label=vname, color=colour, alpha=0.7)

    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Cross-mode IoU")
    ax.set_title("IoU Stability over Frames")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=5, ncol=2, loc="lower right")
    _save_fig(fig, "iou_over_frames")


def plot_temporal_consistency(video_results: List[Dict]) -> None:
    """Bar chart: baseline TC vs. prompted TC per video."""
    videos, b_tcs, g_tcs = [], [], []
    for vr in video_results:
        if "error" in vr:
            continue
        videos.append(vr["video"][:25])
        b_tcs.append(vr.get("baseline_tc_mean", 0))
        g_tcs.append(vr.get("prompted_tc_mean", 0))

    if not videos:
        return

    fig, ax = plt.subplots(figsize=(max(8, len(videos) * 1.2), 5))
    x = np.arange(len(videos))
    w = 0.35
    ax.bar(x - w / 2, b_tcs, w, label="Baseline", color=sns.color_palette("muted")[0])
    ax.bar(x + w / 2, g_tcs, w, label="Prompted", color=sns.color_palette("muted")[1])

    ax.set_xticks(x)
    ax.set_xticklabels(videos, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(r"$\overline{TC}$ (mean inter-frame IoU)")
    ax.set_title("Temporal Consistency: Baseline vs. Prompted")
    ax.set_ylim(0, 1)
    ax.legend()
    _save_fig(fig, "temporal_consistency")


def plot_ablation(ablation_results: List[Dict]) -> None:
    """Bar chart: ablation study – J&F by configuration."""
    if not ablation_results:
        return

    labels = {
        "full_auto": "Full Auto",
        "no_microsam": "Without\nMicroSAM",
        "voice_filtered": "Auto +\nVoice Filter",
    }

    configs = [r["config"] for r in ablation_results]
    means = [r["jf_mean"] for r in ablation_results]
    stds = [r["jf_std"] for r in ablation_results]
    names = [labels.get(c, c) for c in configs]

    fig, ax = plt.subplots(figsize=(6, 4))
    colours = ["#4c72b0", "#c44e52", "#dd8452"]
    x = np.arange(len(configs))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=colours[:len(configs)])
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("J&F vs. Ground Truth")
    ax.set_title("Component Ablation Study")
    ax.set_ylim(0, 1.1)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{m:.3f}", ha="center", va="bottom", fontsize=9)
    _save_fig(fig, "ablation")


def plot_timing(timing_results: List[Dict]) -> None:
    """Horizontal bar chart: component latency breakdown."""
    if not timing_results:
        return

    components = ["microsam_auto_s", "microsam_point_s"]
    labels = ["MicroSAM Auto", "MicroSAM Point"]
    means = [np.mean([r[c] for r in timing_results]) for c in components]
    stds = [np.std([r[c] for r in timing_results]) for c in components]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    y = np.arange(len(labels))
    ax.barh(y, means, xerr=stds, capsize=4, color=sns.color_palette("muted"))
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Latency (seconds)")
    ax.set_title("Per-Component Latency Breakdown")
    for yi, m in zip(y, means):
        ax.text(m + 0.01, yi, f"{m:.3f}s", va="center", fontsize=9)
    _save_fig(fig, "timing_breakdown")


def plot_ecoli_vs_control(frame_results: List[Dict]) -> None:
    """Box plot: IoU distribution for E. coli vs control videos."""
    ecoli = [r["cross_iou"] for r in frame_results if r.get("video_type") == "ecoli"]
    control = [r["cross_iou"] for r in frame_results if r.get("video_type") == "control"]

    if not ecoli and not control:
        return

    fig, ax = plt.subplots(figsize=(5, 4))
    data_to_plot = []
    labels = []
    if ecoli:
        data_to_plot.append(ecoli)
        labels.append(f"E. coli\n(n={len(ecoli)})")
    if control:
        data_to_plot.append(control)
        labels.append(f"Control\n(n={len(control)})")

    bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True, widths=0.5)
    colours = ["#4c72b0", "#dd8452"]
    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.7)

    ax.set_ylabel("Cross-mode IoU")
    ax.set_title("Segmentation Quality: E. coli vs. Control")
    ax.set_ylim(0, 1)
    _save_fig(fig, "stained_vs_control")


def plot_correlation_matrix(frame_results: List[Dict]) -> None:
    """Correlation heatmap: brightness, contrast, edge density vs. metrics."""
    if len(frame_results) < 10:
        return

    features = ["brightness", "contrast", "edge_density",
                 "cross_iou", "cross_dice", "cross_JF"]

    data = {}
    for feat in features:
        vals = [r.get(feat, 0) for r in frame_results]
        data[feat] = vals

    import pandas as pd
    df = pd.DataFrame(data)
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                ax=ax, square=True, linewidths=0.5)
    ax.set_title("Feature–Metric Correlation Matrix")
    _save_fig(fig, "correlation_matrix")


# ======================================================================
# 4. New Benchmark Tables and Plots (WER, Intra-Rater, Efficiency)
# ======================================================================

def generate_wer_table(wer_data: Dict) -> str:
    """Table: Whisper domain-term WER results."""
    wer = wer_data.get("wer", {})
    resilience = wer_data.get("extraction_resilience", {})

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Whisper domain-term transcription accuracy. WER is computed on "
        r"15 domain sentences reflecting observed Whisper errors on biomedical terminology. "
        r"Class preservation measures how often the prompt extraction pipeline "
        r"recovers the correct object class despite transcription errors.}",
        r"  \label{tab:wer_analysis}",
        r"  \begin{tabular}{l r}",
        r"    \toprule",
        r"    Metric & Value \\",
        r"    \midrule",
        f"    Test Sentences & {wer.get('n_pairs', 0)} \\\\",
        f"    Aggregate WER & {wer.get('aggregate_wer', 0) * 100:.1f}\\% \\\\",
        f"    Mean Per-Sentence WER & {wer.get('mean_wer', 0):.3f}$\\pm${wer.get('std_wer', 0):.3f} \\\\",
        f"    Total Reference Words & {wer.get('total_ref_words', 0)} \\\\",
        f"    Total Errors (S+D+I) & {wer.get('total_errors', 0)} \\\\",
        r"    \midrule",
        f"    Class Preservation Rate & {resilience.get('mean_class_preservation', 0) * 100:.1f}\\% \\\\",
        f"    Min Class Preservation & {resilience.get('min_class_preservation', 0) * 100:.1f}\\% \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def generate_intra_rater_table(intra_data: Dict) -> str:
    """Table: Intra-rater reliability results."""
    if intra_data.get("error"):
        return "% Intra-rater data contains error: " + str(intra_data.get("error"))

    # Support both formats: model-free annotation (n_frames) and HITL runs (pair_results)
    pair_results = intra_data.get("pair_results", [])
    n_runs = intra_data.get("n_runs", 2)
    overall_iou = intra_data.get("overall_mean_iou", 0)
    overall_std = intra_data.get("overall_std_iou", 0)
    ci = intra_data.get("overall_iou_ci", intra_data.get("iou_ci"))

    # Count total frames from pair results
    n_frames = 0
    if pair_results:
        n_frames = pair_results[0].get("n_frames", 0)
    elif intra_data.get("n_frames"):
        n_frames = intra_data["n_frames"]

    n_videos = len(intra_data.get("per_video", {}))

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Intra-rater reliability: pairwise IoU agreement across "
        f"{n_runs} independent HITL segmentation runs on the same frames, "
        r"capturing combined human click-placement and model segmentation variability.}",
        r"  \label{tab:intra_rater}",
        r"  \begin{tabular}{l r}",
        r"    \toprule",
        r"    Metric & Value \\",
        r"    \midrule",
        f"    Segmentation Runs & {n_runs} \\\\",
        f"    Run Pairs Compared & {len(pair_results)} \\\\",
        f"    Frames per Pair & {n_frames} \\\\",
        f"    Videos & {n_videos} \\\\",
        f"    Overall Mean IoU & {overall_iou:.3f}$\\pm${overall_std:.3f} \\\\",
    ]

    if ci:
        lines.append(
            f"    95\\% CI (IoU) & [{ci.get('ci_lower', 0):.3f}, {ci.get('ci_upper', 0):.3f}] \\\\"
        )

    # Per-pair breakdown
    if pair_results:
        lines.append(r"    \midrule")
        for pr in pair_results:
            lines.append(
                f"    Run {pr['run_a']+1} vs {pr['run_b']+1} & "
                f"{pr['mean_iou']:.3f} \\\\"
            )

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_efficiency_table(eff_data: Dict) -> str:
    """Table: Voice vs text annotation efficiency."""
    eff = eff_data.get("efficiency", {})
    voice = eff.get("voice", {})
    text = eff.get("text", {})

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Annotation efficiency comparison. Voice timing is "
        r"real wall-clock from recorded sessions; text timing is estimated "
        r"(40~WPM + 3\,s navigation overhead per frame).}",
        r"  \label{tab:efficiency}",
        r"  \begin{tabular}{l r r r}",
        r"    \toprule",
        r"    Modality & Sessions & Time/Frame (s) & Total Frames \\",
        r"    \midrule",
    ]

    if voice:
        lines.append(
            f"    Voice (per-frame) & {voice.get('n', 0)} & "
            f"{voice.get('time_per_frame_s', 0):.2f} & "
            f"{voice.get('total_frames', 0)} \\\\"
        )
    if text:
        lines.append(
            f"    Text (per-frame) & {text.get('n', 0)} & "
            f"{text.get('time_per_frame_s', 0):.2f} & "
            f"{text.get('total_frames', 0)} \\\\"
        )

    lines.append(r"    \midrule")

    speedup = eff.get("speedup_factor", 0)
    if speedup:
        lines.append(f"    \\textbf{{Voice speedup over text}} & \\multicolumn{{3}}{{c}}{{\\textbf{{{speedup:.1f}$\\times$}}}} \\\\")

    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_published_baselines_table(baselines: Dict) -> str:
    """Table: published results from the literature for context."""
    methods = baselines.get("methods", [])
    if not methods:
        return ""
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Published results from the literature. These are reported "
        r"numbers from original papers on \emph{their} benchmark datasets, not "
        r"re-runs on our data. Our lifetime-fluorescence microscopy domain differs "
        r"substantially from these benchmarks; the table provides context, not "
        r"direct comparison.}",
        r"  \label{tab:published_baselines}",
        r"  \begin{tabular}{l l l r l}",
        r"    \toprule",
        r"    \textbf{Method} & \textbf{Dataset} & \textbf{Metric} & \textbf{Score} & \textbf{Notes} \\",
        r"    \midrule",
    ]
    for m in methods:
        name = _tex_escape(m["method"])
        ds = _tex_escape(m["dataset"])
        metric = _tex_escape(m["metric"])
        val = f"{m['value']:.3f}"
        notes = _tex_escape(m.get("notes", "")[:40])
        lines.append(f"    {name} & {ds} & {metric} & {val} & {notes} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_gt_evaluation_table(gt_data: Dict) -> str:
    """Table: ground truth J&F scores across available conditions."""
    if gt_data.get("error"):
        return ""
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Segmentation quality against manually annotated ground truth. "
        r"$\mathcal{J}$: region Jaccard, $\mathcal{F}$: boundary F-measure, "
        r"$\mathcal{J\&F}$: mean of both. Bootstrap 95\% CIs in brackets.}",
        r"  \label{tab:gt_evaluation}",
        r"  \begin{tabular}{l r r r}",
        r"    \toprule",
        r"    \textbf{Condition} & $\mathcal{J}$ $\uparrow$ "
        r"& $\mathcal{F}$ $\uparrow$ & $\mathcal{J\&F}$ $\uparrow$ \\",
        r"    \midrule",
    ]
    for label, key in [("Baseline (auto)", "baseline"),
                       ("Voice-filtered", "voice_filtered"),
                       ("HITL point-prompted", "prompted")]:
        d = gt_data.get(key, {})
        # Skip conditions with no real data (mean_JF == 0 and no CI)
        mean_jf = d.get("mean_JF", 0)
        if not d or (mean_jf == 0 and not d.get("ci_JF")):
            continue
        ci = d.get("ci_JF", {})
        ci_str = (f"[{ci.get('ci_lower', 0):.3f}, {ci.get('ci_upper', 0):.3f}]"
                  if ci else "---")
        lines.append(
            f"    {label} & {d.get('mean_J', 0):.3f} & "
            f"{d.get('mean_F', 0):.3f} & "
            f"{mean_jf:.3f} {ci_str} \\\\"
        )
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ===================================================================
# E15: Cross-Domain Analysis Table
# ===================================================================

def generate_cross_domain_table(cd_data: Dict) -> str:
    """Table: cross-domain comparison of pipeline performance."""
    if not cd_data or cd_data.get("error"):
        return ""
    ext_auto = cd_data.get("external_auto_baseline", {})
    int_auto = cd_data.get("internal_auto_baseline", {})
    ext_click = cd_data.get("external_click", {})
    int_click = cd_data.get("internal_click", {})
    ext_voice = cd_data.get("external_voice", {})
    int_voice = cd_data.get("internal_voice", {})
    livecell_jf = cd_data.get("livecell_auto_jf", 0)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Cross-domain comparison: pipeline performance on external "
        r"higher-contrast \emph{E.~coli} data versus low-contrast "
        r"lifetime-fluorescence data. LIVECell validation on 20 synthetic "
        r"phase-contrast images included for reference.}",
        r"  \label{tab:cross_domain}",
        r"  \begin{tabular}{l r r r}",
        r"    \toprule",
        r"    \textbf{Domain} & \textbf{$n$} & "
        r"\textbf{Condition} & \textbf{$\mathcal{J\!\&\!F}$} \\",
        r"    \midrule",
        f"    External \\emph{{E.~coli}} & {ext_auto.get('n', 0)} "
        f"& Auto baseline & {ext_auto.get('mean', 0):.3f} \\\\",
        f"    & {ext_click.get('n', 0)} "
        f"& HITL click (best) & {ext_click.get('best_hitl', 0):.3f} \\\\",
        f"    & {ext_voice.get('n', 0)} "
        f"& Voice-filtered & {ext_voice.get('voice_mean', 0):.3f} \\\\",
        r"    \midrule",
        f"    Lifetime-fluorescence & {int_auto.get('n', 0)} "
        f"& Auto baseline & {int_auto.get('mean', 0):.3f} \\\\",
        f"    & {int_click.get('n', 0)} "
        f"& HITL click (mean) & {int_click.get('hitl_mean', 0):.3f} \\\\",
        f"    & {int_voice.get('n', 0)} "
        f"& Voice-filtered & {int_voice.get('voice_mean', 0):.3f} \\\\",
        r"    \midrule",
        f"    LIVECell (phase-contrast) & {cd_data.get('livecell_n_images', 0)} "
        f"& Auto baseline & {livecell_jf:.3f} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# ===================================================================
# E16: Prosodic Active-Learning Evaluation Table
# ===================================================================

def generate_prosodic_al_table(pa_data: Dict) -> str:
    """Table: voice confidence vs annotation quality analysis."""
    if not pa_data or pa_data.get("error"):
        return ""
    high = pa_data.get("high_confidence_group", {})
    low = pa_data.get("low_confidence_group", {})
    corr = pa_data.get("correlation", {})
    cum = pa_data.get("cumulative_review", {})

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Prosodic active-learning evaluation: text-based confidence "
        r"proxy (computed from transcription specificity, hedging, and directness) "
        r"vs.\ segmentation quality. Higher-confidence annotations correspond to "
        r"higher-quality frames.}",
        r"  \label{tab:prosodic_al}",
        r"  \begin{tabular}{l r r}",
        r"    \toprule",
        r"    \textbf{Metric} & \textbf{Value} & \textbf{$p$} \\",
        r"    \midrule",
        f"    Sessions analysed & {pa_data.get('n_sessions', 0)} & \\\\",
        f"    Median confidence & {pa_data.get('median_confidence', 0):.3f} & \\\\",
        r"    \midrule",
        f"    High-confidence group ($n={high.get('n', 0)}$) mean "
        f"$\\mathcal{{J\\!\\&\\!F}}$ & {high.get('mean_jf', 0):.3f} & \\\\",
        f"    Low-confidence group ($n={low.get('n', 0)}$) mean "
        f"$\\mathcal{{J\\!\\&\\!F}}$ & {low.get('mean_jf', 0):.3f} & \\\\",
        r"    \midrule",
        f"    Pearson $r$ (confidence vs.\\ $\\mathcal{{J\\!\\&\\!F}}$) "
        f"& {corr.get('pearson_r', 0):.3f} & {corr.get('pearson_p', 0):.3f} \\\\",
        f"    Spearman $\\rho$ & {corr.get('spearman_r', 0):.3f} & "
        f"{corr.get('spearman_p', 0):.3f} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# ===================================================================
# E17: Interaction Efficiency Table
# ===================================================================

def generate_interaction_efficiency_table(ie_data: Dict) -> str:
    """Table: voice vs text annotation timing A/B comparison."""
    if not ie_data or ie_data.get("error"):
        return ""

    sig = ie_data.get("significance", {})
    sig_str = (f"$p = {sig.get('p_value', 0):.4f}$"
               if sig.get("p_value") is not None else "---")

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Interaction efficiency: self-timed voice vs.\ text "
        r"annotation comparison. Voice achieves "
        f"{ie_data.get('speedup_factor', 0):.1f}" r"$\times$ speedup "
        r"over text input (Mann-Whitney $U$, " + sig_str + r").}",
        r"  \label{tab:interaction_efficiency}",
        r"  \begin{tabular}{l r r r}",
        r"    \toprule",
        r"    \textbf{Modality} & \textbf{Sessions} & "
        r"\textbf{Time/frame (s)} & \textbf{Throughput (fps)} \\",
        r"    \midrule",
        f"    Voice & {ie_data.get('voice_sessions', 0)} "
        f"& {ie_data.get('voice_per_frame', 0):.2f} "
        f"& {ie_data.get('voice_throughput_fps', 0):.2f} \\\\",
        f"    Text & {ie_data.get('text_sessions', 0)} "
        f"& {ie_data.get('text_per_frame', 0):.2f} "
        f"& {ie_data.get('text_throughput_fps', 0):.2f} \\\\",
        r"    \midrule",
        f"    \\textbf{{Speedup}} & & "
        f"\\multicolumn{{2}}{{r}}{{\\textbf{{{ie_data.get('speedup_factor', 0):.1f}$\\times$}}}} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def generate_contrast_routing_table(cr_data: Dict) -> str:
    """Table: contrast-adaptive routing strategy results."""
    if not cr_data:
        return ""

    corr = cr_data.get("correlation", {})
    r_val = corr.get("pearson_r", 0)
    r_p = corr.get("pearson_p", 0)

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Contrast-adaptive routing: per-frame strategy selection "
        r"based on image contrast. Oracle selects the best strategy per frame; "
        r"threshold-based routing uses a single contrast cutoff.}",
        r"  \label{tab:contrast_routing}",
        r"  \begin{tabular}{l r r}",
        r"    \toprule",
        r"    \textbf{Strategy} & \textbf{Mean $\mathcal{J\!\&\!F}$} & \textbf{$\Delta$ vs.\ auto} \\",
        r"    \midrule",
        f"    All automatic & {cr_data.get('all_auto_jf', 0):.3f} & --- \\\\",
        f"    All HITL (best click) & {cr_data.get('all_hitl_jf', 0):.3f}"
        f" & {cr_data.get('all_hitl_jf', 0) - cr_data.get('all_auto_jf', 0):+.3f} \\\\",
        f"    Contrast threshold ($t = {cr_data.get('best_threshold', 0):.0f}$)"
        f" & {cr_data.get('best_routed_jf', 0):.3f}"
        f" & {cr_data.get('improvement_over_auto', 0):+.3f} \\\\",
        f"    Oracle (per-frame best) & {cr_data.get('oracle_jf', 0):.3f}"
        f" & {cr_data.get('oracle_improvement_over_auto', 0):+.3f} \\\\",
        r"    \midrule",
        r"    \multicolumn{3}{l}{" +
        f"Pearson $r$(contrast, $\\Delta$) = {r_val:.3f} ($p = {r_p:.3f}$); "
        f"$n = {cr_data.get('n_frames', 0)}$ frames; "
        f"HITL wins on {cr_data.get('n_hitl_positive', 0)}/{cr_data.get('n_frames', 0)}" + r"} \\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def plot_wer_analysis(wer_data: Dict) -> None:
    """Bar chart: per-sentence WER and class preservation."""
    wer = wer_data.get("wer", {})
    per_pair = wer.get("per_pair", [])
    if not per_pair:
        return

    wers = [p["wer"] for p in per_pair]
    refs = [p.get("reference", "")[:30] for p in per_pair]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # WER per sentence
    x = np.arange(len(wers))
    colours = ["#c44e52" if w > 0 else "#4c72b0" for w in wers]
    ax1.barh(x, wers, color=colours)
    ax1.set_yticks(x)
    ax1.set_yticklabels(refs, fontsize=6)
    ax1.set_xlabel("Word Error Rate")
    ax1.set_title("WER per Domain Sentence")
    ax1.invert_yaxis()

    # Class preservation
    resilience = wer_data.get("extraction_resilience", {})
    res_pairs = resilience.get("per_pair", [])
    if res_pairs:
        preserv = [p["class_preservation_rate"] for p in res_pairs]
        ax2.barh(x, preserv, color=["#55a868" if p >= 1.0 else "#dd8452" for p in preserv])
        ax2.set_yticks(x)
        ax2.set_yticklabels(refs, fontsize=6)
        ax2.set_xlabel("Class Preservation Rate")
        ax2.set_title("Prompt Extraction Resilience to WER")
        ax2.set_xlim(0, 1.1)
        ax2.invert_yaxis()

    _save_fig(fig, "wer_analysis")


def plot_gt_jf_comparison(gt_data: Dict) -> None:
    """Grouped bar chart: J, F, J&F for baseline vs voice-filtered vs prompted."""
    if gt_data.get("error"):
        return

    conditions = []
    j_vals = []
    f_vals = []
    jf_vals = []

    for label, key in [("Baseline\n(auto)", "baseline"),
                        ("Voice-\nfiltered", "voice_filtered"),
                        ("HITL\nprompted", "prompted")]:
        d = gt_data.get(key, {})
        if d:
            conditions.append(label)
            j_vals.append(d.get("mean_J", 0))
            f_vals.append(d.get("mean_F", 0))
            jf_vals.append(d.get("mean_JF", 0))

    if not conditions:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(conditions))
    width = 0.25

    bars1 = ax.bar(x - width, j_vals, width, label="J (Jaccard)", color="#4c72b0")
    bars2 = ax.bar(x, f_vals, width, label="F (Boundary)", color="#55a868")
    bars3 = ax.bar(x + width, jf_vals, width, label="J&F (Mean)", color="#c44e52")

    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Ground Truth Evaluation: Segmentation Quality by Condition")
    ax.set_ylim(0, max(max(j_vals + f_vals + jf_vals) * 1.3, 0.1))
    ax.legend(fontsize=9)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=7)

    _save_fig(fig, "gt_jf_comparison")


def plot_efficiency_comparison(eff_data: Dict) -> None:
    """Bar chart comparing voice and text annotation throughput."""
    eff = eff_data.get("efficiency", {})
    voice = eff.get("voice", {})
    text = eff.get("text", {})

    modalities = ["Text\n(per-frame)", "Voice\n(per-frame)"]
    times = [
        text.get("time_per_frame_s", 0),
        voice.get("time_per_frame_s", 0),
    ]

    fig, ax = plt.subplots(figsize=(5, 4))
    x = np.arange(len(modalities))
    colours = ["#dd8452", "#4c72b0"]
    bars = ax.bar(x, times, color=colours, width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(modalities, fontsize=9)
    ax.set_ylabel("Time per Frame (seconds)")
    ax.set_title("Annotation Efficiency by Modality")
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{t:.1f}s", ha="center", va="bottom", fontsize=9)
    _save_fig(fig, "efficiency_comparison")


# ======================================================================
# 5. Side-by-side Frame Comparisons
# ======================================================================

def generate_comparisons(
    frame_results: List[Dict],
    n_comparisons: int = 5,
) -> None:
    """Generate side-by-side comparison images: Original | Baseline | Prompted."""
    proc = AIProcessor()

    sorted_rows = sorted(frame_results, key=lambda r: r["cross_iou"])
    picks = sorted_rows[:n_comparisons] + sorted_rows[-n_comparisons:]
    seen = set()

    for row in picks:
        key = (row["video"], row["frame_idx"])
        if key in seen:
            continue
        seen.add(key)

        vpath = proc.get_video_path(row["video"])
        frame = proc.extract_frame(vpath, row["frame_idx"])
        if frame is None:
            continue

        # Baseline
        b_masks, _ = proc.segmenter.auto_segment(frame)
        b_boxes = proc._masks_to_boxes(b_masks)
        b_overlay = create_overlay(frame, b_masks, b_boxes) if b_masks else frame.copy()

        # Point-prompted (centroids from baseline as simulated HITL clicks)
        centroids = []
        for mask in b_masks:
            coords = np.argwhere(mask > 0)
            if len(coords) == 0:
                continue
            cy = int(coords[:, 0].mean())
            cx = int(coords[:, 1].mean())
            centroids.append([cx, cy])
        if centroids:
            g_masks = proc.segmenter.segment_with_points(
                frame, centroids, [1] * len(centroids)
            )
            g_boxes = proc._masks_to_boxes(g_masks)
            g_scores = [1.0] * len(g_masks)
        else:
            g_masks, g_boxes, g_scores = [], [], []
        g_overlay = create_overlay(frame, g_masks, g_boxes, g_scores) if g_masks else frame.copy()

        # Compose side-by-side
        h, w = frame.shape[:2]
        canvas = np.zeros((h + 40, w * 3 + 20, 3), dtype=np.uint8)
        canvas[:] = 255

        def _put(img, col):
            x_off = col * (w + 10)
            canvas[30:30 + h, x_off:x_off + w] = img

        _put(frame, 0)
        _put(b_overlay, 1)
        _put(g_overlay, 2)

        # Labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, "Original", (10, 22), font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Baseline", (w + 20, 22), font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Point-prompted", (2 * w + 30, 22), font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

        iou_label = f"IoU={row['cross_iou']:.3f}"
        cv2.putText(canvas, iou_label, (2 * w + 30, h + 35), font, 0.5, (80, 80, 80), 1, cv2.LINE_AA)

        fname = f"{row['video'][:20]}_f{row['frame_idx']}.png"
        fname = fname.replace(" ", "_")
        out_path = COMP_DIR / fname
        cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        print(f"  Saved comparison: {out_path.name}")


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate LaTeX tables, plots, and comparison images.",
    )
    parser.add_argument(
        "--results", type=str,
        default=str(RESULTS_DIR / "experiment_results.json"),
        help="Path to experiment_results.json.",
    )
    parser.add_argument(
        "--no-comparisons", action="store_true",
        help="Skip generating comparison images (requires model loading).",
    )
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        print("Run 'python run_experiments.py' first.")
        sys.exit(1)

    with open(results_path) as f:
        data = json.load(f)

    # Also load self-evaluation results if available
    self_eval_path = RESULTS_DIR / "self_evaluation" / "self_evaluation_results.json"
    if self_eval_path.exists():
        with open(self_eval_path) as f:
            se = json.load(f)
        # Merge self-evaluation keys directly
        if "intra_rater" in se:
            data["intra_rater_reliability"] = se["intra_rater"]
        if "wer" in se:
            data["wer_analysis"] = se["wer"]
        if "efficiency" in se:
            data["efficiency_data"] = se["efficiency"]

    # Support both old-format keys and new E1/E2/... keys
    frame_results = data.get("frame_results", [])
    video_results = data.get("video_results", [])
    ablation_results = data.get("ablation_results", [])
    timing_results = data.get("timing_results", [])
    stained_vs_control = data.get("stained_vs_control", {})
    prompt_extraction = data.get("prompt_extraction_accuracy", {})
    voice_correction = data.get("voice_correction_accuracy", {})
    hitl_analysis = data.get("hitl_analysis", {})
    statistical_tests = data.get("statistical_tests", {})
    wer_analysis = data.get("wer_analysis", {})
    intra_rater = data.get("intra_rater_reliability", {})
    published_baselines = data.get("published_baselines", {})
    gt_evaluation = data.get("ground_truth_evaluation", {})

    # Map new-format keys into gt_evaluation for table generation
    e1 = data.get("E1_baseline_vs_gt", {})
    e2 = data.get("E2_voice_filter_vs_gt", {})
    e13 = data.get("E13_real_hitl", {})
    if e1 and not gt_evaluation:
        ab = e1.get("auto_baseline", {})
        gt_evaluation = {
            "baseline": {
                "mean_J": ab.get("J_mean", 0),
                "mean_F": ab.get("F_mean", 0),
                "mean_JF": ab.get("J&F_mean", 0),
                "ci_JF": ab.get("ci", {}),
            },
            "voice_filtered": {
                "mean_J": 0, "mean_F": 0,
                "mean_JF": e2.get("voice_mean", 0) if e2 else 0,
            },
            "prompted": {
                "mean_J": 0, "mean_F": 0,
                "mean_JF": e13.get("hitl_mean", 0) if e13 else 0,
            },
        }

    # Map new prompt extraction / correction keys
    e7 = data.get("E7_prompt_extraction", {})
    if e7 and not prompt_extraction:
        prompt_extraction = {
            "class_accuracy": e7.get("accuracy", 0),
            "total": e7.get("n_tests", 0),
            "details": e7.get("details", []),
        }

    e8 = data.get("E8_correction_parsing", {})
    if e8 and not voice_correction:
        voice_correction = {
            "action_accuracy": e8.get("accuracy", 0),
            "total": e8.get("n_tests", 0),
            "details": e8.get("details", []),
        }

    # Map new temporal propagation keys
    e3 = data.get("E3_temporal", {})
    if e3 and not video_results:
        for pv in e3.get("per_video", []):
            video_results.append({
                "video": pv.get("video", ""),
                "baseline_tc_mean": pv.get("baseline_tc_mean", 0),
                "prompted_tc_mean": pv.get("prompted_tc_mean", 0),
            })

    # Map new ablation keys
    e4 = data.get("E4_ablation", {})
    if e4 and not ablation_results:
        for config_name in ["full_auto", "no_microsam", "voice_filtered"]:
            cond = e4.get(config_name, {})
            if cond:
                ablation_results.append({
                    "config": config_name,
                    "jf_mean": cond.get("J&F_mean", 0),
                    "jf_std": cond.get("J&F_std", 0),
                    "n": cond.get("n", 0),
                })

    # Map new timing keys
    e5 = data.get("E5_timing", {})
    if e5 and not timing_results:
        timing_results = [{
            "microsam_auto_s": e5.get("microsam_auto", {}).get("mean_ms", 0) / 1000,
            "microsam_point_s": e5.get("microsam_point", {}).get("mean_ms", 0) / 1000,
            "prompt_extraction_s": e5.get("prompt_extraction", {}).get("mean_ms", 0) / 1000,
        }]

    print(f"Loaded {len(frame_results)} frame results, "
          f"{len(video_results)} video results, "
          f"{len(ablation_results)} ablation rows, "
          f"{len(timing_results)} timing rows.\n")

    # Create output dirs
    for d in [TABLES_DIR, FIGURES_DIR, COMP_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # ---- LaTeX Tables ----
    print("Generating LaTeX tables …")

    def _save_table(content: str, name: str) -> None:
        (TABLES_DIR / name).write_text(content, encoding="utf-8")
        print(f"  Saved tables/{name}")

    if frame_results:
        _save_table(generate_frame_metrics_table(frame_results), "frame_metrics.tex")
        _save_table(generate_per_video_table(frame_results), "per_video_metrics.tex")

    if video_results:
        _save_table(generate_video_tc_table(video_results), "temporal_consistency.tex")

    if ablation_results:
        _save_table(generate_ablation_table(ablation_results), "ablation.tex")

    if timing_results:
        _save_table(generate_timing_table(timing_results), "timing.tex")

    if stained_vs_control:
        _save_table(generate_ecoli_vs_control_table(stained_vs_control), "stained_vs_control.tex")

    if prompt_extraction:
        _save_table(generate_prompt_extraction_table(prompt_extraction), "prompt_extraction.tex")

    if voice_correction:
        _save_table(generate_voice_correction_table(voice_correction), "voice_correction.tex")

    _save_table(generate_hitl_table(hitl_analysis), "hitl_corrections.tex")

    if statistical_tests:
        _save_table(generate_statistical_summary_table(statistical_tests), "statistical_tests.tex")

    if wer_analysis:
        _save_table(generate_wer_table(wer_analysis), "wer_analysis.tex")

    if intra_rater:
        _save_table(generate_intra_rater_table(intra_rater), "intra_rater.tex")

    # Efficiency table
    eff_table_data = {}
    if data.get("efficiency_data"):
        eff_table_data["efficiency"] = data["efficiency_data"]
    if eff_table_data:
        _save_table(generate_efficiency_table(eff_table_data), "efficiency.tex")

    if published_baselines:
        _save_table(generate_published_baselines_table(published_baselines),
                   "published_baselines.tex")

    if gt_evaluation and not gt_evaluation.get("error"):
        _save_table(generate_gt_evaluation_table(gt_evaluation),
                   "gt_evaluation.tex")

    # New E15/E16/E17 tables
    cross_domain = data.get("E15_cross_domain") or data.get("cross_domain")
    if cross_domain and not cross_domain.get("error"):
        _save_table(generate_cross_domain_table(cross_domain),
                   "cross_domain.tex")

    prosodic_al = data.get("E16_prosodic_al") or data.get("prosodic_al")
    if prosodic_al and not prosodic_al.get("error"):
        _save_table(generate_prosodic_al_table(prosodic_al),
                   "prosodic_al.tex")

    interaction_eff = (data.get("E17_interaction_efficiency")
                       or data.get("interaction_efficiency"))
    if interaction_eff and not interaction_eff.get("error"):
        _save_table(generate_interaction_efficiency_table(interaction_eff),
                   "interaction_efficiency.tex")

    contrast_routing = data.get("E18_contrast_routing")
    if contrast_routing and not contrast_routing.get("error"):
        _save_table(generate_contrast_routing_table(contrast_routing),
                   "contrast_routing.tex")

    # ---- Plots ----
    print("\nGenerating plots …")
    sns.set_theme(style="whitegrid", font_scale=1.1)

    if frame_results:
        plot_iou_by_video(frame_results)
        plot_jf_by_video(frame_results)
        plot_instances_comparison(frame_results)
        plot_iou_over_frames(frame_results)
        plot_ecoli_vs_control(frame_results)
        plot_correlation_matrix(frame_results)

    if video_results:
        plot_temporal_consistency(video_results)

    if ablation_results:
        plot_ablation(ablation_results)

    if timing_results:
        plot_timing(timing_results)

    if wer_analysis:
        plot_wer_analysis(wer_analysis)

    if gt_evaluation and not gt_evaluation.get("error"):
        plot_gt_jf_comparison(gt_evaluation)

    # ---- Comparisons ----
    if not args.no_comparisons and frame_results:
        print("\nGenerating frame comparisons …")
        generate_comparisons(frame_results, n_comparisons=5)

    print("\nAll outputs saved to results/")


if __name__ == "__main__":
    main()
