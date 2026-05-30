"""
visualization.py
Result visualisation utilities for CyberLLM-NER.

Functions
---------
plot_confusion_matrix     – heatmap of entity-type confusion
plot_per_type_f1          – grouped bar chart comparing methods per entity type
plot_ablation             – horizontal bar chart for ablation study
plot_data_efficiency      – line chart of F1 vs training data fraction
plot_radar                – radar chart for per-type F1 scores
plot_attention_heatmap    – cross-attention weight heatmap for a single sentence
highlight_entities_html   – generate colour-coded HTML annotation for a sentence
"""

import os
from typing import List, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# Colour palette consistent with the paper figures
PALETTE = {
    "BiLSTM-CRF":    "#4472C4",
    "BERT-NER":      "#ED7D31",
    "SecBERT":       "#A9D18E",
    "GPT-3.5+ICL":   "#FFC000",
    "ChatGPT+CoT":   "#5B9BD5",
    "CyberLLM-NER":  "#C00000",
}

ENTITY_COLORS = {
    "MAL": "#FF6B6B",
    "VUL": "#FFA500",
    "ATT": "#4169E1",
    "TA":  "#9B59B6",
    "SW":  "#27AE60",
    "IOC": "#E67E22",
}


# ─────────────────────────────────────────────────────────────────────────────
# Confusion matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    matrix: np.ndarray,
    labels: List[str],
    output_path: str,
    title: str = "Entity Type Confusion Matrix",
    normalize: bool = True,
):
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        matrix = matrix.astype(float) / row_sums

    fig, ax = plt.subplots(figsize=(max(6, len(labels)), max(5, len(labels) - 1)))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("Gold", fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")

    thresh = 0.5 if normalize else matrix.max() / 2
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = f"{matrix[i, j]:.2f}" if normalize else str(int(matrix[i, j]))
            color = "white" if matrix[i, j] > thresh else "black"
            ax.text(j, i, val, ha="center", va="center", fontsize=10, color=color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Per-type F1 grouped bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_per_type_f1(
    per_type_results: Dict[str, Dict[str, float]],
    entity_types: List[str],
    output_path: str,
    title: str = "Per-Entity-Type F1 Scores",
):
    """
    Args:
        per_type_results: {method_name: {entity_type: f1_score}}
        entity_types: ordered list of entity type labels
    """
    methods = list(per_type_results.keys())
    x = np.arange(len(entity_types))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, method in enumerate(methods):
        scores = [per_type_results[method].get(et, 0.0) * 100 for et in entity_types]
        offset = (i - len(methods) / 2 + 0.5) * width
        bars = ax.bar(x + offset, scores, width * 0.9,
                      label=method, color=PALETTE.get(method, f"C{i}"), zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(entity_types, fontsize=13)
    ax.set_ylabel("F1 Score (%)", fontsize=13)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Ablation study bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_ablation(
    variants: List[str],
    f1_scores: List[float],
    output_path: str,
    title: str = "Ablation Study – F1 Score on DNRTI",
    baseline_f1: Optional[float] = None,
):
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#C00000" if v.startswith("CyberLLM") else "#4472C4" for v in variants]
    bars = ax.barh(variants, f1_scores, color=colors, edgecolor="#333", linewidth=0.8, zorder=3)

    for bar, val in zip(bars, f1_scores):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", fontsize=11, fontweight="bold")

    if baseline_f1 is not None:
        ax.axvline(baseline_f1, color="#333", linestyle="--", linewidth=1.5,
                   label=f"Full model ({baseline_f1:.1f})")
        ax.legend(fontsize=11)

    ax.set_xlabel("F1 Score (%)", fontsize=13)
    ax.set_xlim(60, max(f1_scores) + 5)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.xaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Data efficiency line chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_data_efficiency(
    fractions: List[float],
    method_scores: Dict[str, List[float]],
    output_path: str,
    title: str = "Data Efficiency – F1 vs Training Data Fraction (DNRTI)",
):
    fig, ax = plt.subplots(figsize=(10, 6))
    for method, scores in method_scores.items():
        color = PALETTE.get(method, None)
        lw = 2.5 if method == "CyberLLM-NER" else 1.5
        ls = "-" if method == "CyberLLM-NER" else "--"
        ax.plot([f * 100 for f in fractions], scores,
                marker="o", label=method, color=color,
                linewidth=lw, linestyle=ls, markersize=6, zorder=3)

    ax.set_xlabel("Training Data (%)", fontsize=13)
    ax.set_ylabel("F1 Score (%)", fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks([f * 100 for f in fractions])
    ax.legend(fontsize=11, loc="lower right")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Radar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_radar(
    entity_types: List[str],
    method_scores: Dict[str, List[float]],
    output_path: str,
    title: str = "Per-Entity-Type F1 Radar Chart (DNRTI)",
):
    N = len(entity_types)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles[:-1]), entity_types, fontsize=12)
    ax.set_ylim(50, 100)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_yticklabels(["60", "70", "80", "90", "100"], fontsize=9, color="grey")

    for method, scores in method_scores.items():
        values = scores + scores[:1]
        color = PALETTE.get(method, None)
        lw = 2.5 if method == "CyberLLM-NER" else 1.5
        ax.plot(angles, values, linewidth=lw, label=method, color=color)
        ax.fill(angles, values, alpha=0.08, color=color)

    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Attention heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_attention_heatmap(
    attn_weights: np.ndarray,
    query_tokens: List[str],
    key_tokens: List[str],
    output_path: str,
    title: str = "Cross-Attention Weights (Head 1)",
):
    """
    Args:
        attn_weights: (L_q, L_k) attention weight matrix (already averaged or
                      selected from a specific head).
    """
    fig, ax = plt.subplots(figsize=(max(8, len(key_tokens) // 2),
                                    max(5, len(query_tokens) // 2)))
    im = ax.imshow(attn_weights, cmap="YlOrRd", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    ax.set_xticks(range(len(key_tokens)))
    ax.set_xticklabels(key_tokens, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(query_tokens)))
    ax.set_yticklabels(query_tokens, fontsize=9)
    ax.set_xlabel("Key tokens (LLM representations)", fontsize=11)
    ax.set_ylabel("Query tokens (BiLSTM representations)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# HTML entity highlighting
# ─────────────────────────────────────────────────────────────────────────────

_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  body {{ font-family: monospace; font-size: 15px; line-height: 2; padding: 20px; }}
  .entity {{ border-radius: 4px; padding: 2px 6px; margin: 0 2px; font-weight: bold; }}
  .label {{ font-size: 10px; vertical-align: super; margin-left: 2px; }}
  {styles}
</style>
</head>
<body>
{body}
</body>
</html>"""


def highlight_entities_html(
    tokens: List[str],
    labels: List[str],
    output_path: str,
):
    """
    Generate an HTML file with colour-coded entity highlighting.
    """
    # Build CSS
    styles = "\n  ".join(
        f".ent-{etype} {{ background-color: {col}33; border: 1px solid {col}; color: {col}; }}"
        for etype, col in ENTITY_COLORS.items()
    )

    parts = []
    i = 0
    while i < len(tokens):
        lbl = labels[i]
        if lbl.startswith("B-"):
            etype = lbl[2:]
            j = i + 1
            while j < len(tokens) and labels[j] == f"I-{etype}":
                j += 1
            surface = " ".join(tokens[i:j])
            color_cls = f"ent-{etype}"
            parts.append(
                f'<span class="entity {color_cls}">'
                f'{surface}<sup class="label">{etype}</sup></span>'
            )
            i = j
        else:
            parts.append(tokens[i])
            i += 1

    body = " ".join(parts)
    html = _HTML_TEMPLATE.format(styles=styles, body=body)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved: {output_path}")
