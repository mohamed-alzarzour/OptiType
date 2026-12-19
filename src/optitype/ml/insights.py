"""
Training Insights & Analytics — OptiType v8.0
=============================================
Generates high-contrast, dark/light-aware Matplotlib figures for native
embedding in PySide6 (FigureCanvasQTAgg) and multi-page PDF export.

Fixes from v7:
- High-contrast text in Confusion Matrix (legible dark text on pale cells)
- Gaze Area Map uses iris_y_rel for dramatically cleaner vertical separation
- Single holdout fit shared across Confusion Matrix & Per-Position Accuracy
- Adds Feature Importance (Fisher discriminability) chart
- Removes deprecated Matplotlib boxplot `labels=` argument
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from optitype.core.features import POSITIONS
from optitype.ml import trainer

BG_DARK = "#0c0f18"
CARD_DARK = "#121620"
ACCENT_BLUE = "#18a0f8"
ACCENT_GREEN = "#41cf6e"
TEXT_LIGHT = "#e4e8f4"
TEXT_DIM = "#8a92ad"
RED_HEX = "#f87171"
GRID_DARK = "#252a3a"

POSITION_COLORS: dict[str, str] = {
    "TL": "#f87171",
    "TM": "#facc15",
    "TR": "#41cf6e",
    "BL": "#18a0f8",
    "BM": "#a78bfa",
    "BR": "#fb923c",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG_DARK,
        "axes.facecolor": CARD_DARK,
        "axes.edgecolor": GRID_DARK,
        "axes.labelcolor": TEXT_LIGHT,
        "text.color": TEXT_LIGHT,
        "xtick.color": TEXT_DIM,
        "ytick.color": TEXT_DIM,
        "grid.color": GRID_DARK,
        "grid.alpha": 0.35,
        "font.size": 9.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def generate_sample_distribution(data: pd.DataFrame) -> Figure:
    _apply_style()
    fig = Figure(figsize=(8, 4.2), facecolor=BG_DARK)
    ax = fig.add_subplot(111)

    counts = data["position"].value_counts()
    positions = [p for p in POSITIONS if p in counts.index]
    values = [int(counts.get(p, 0)) for p in positions]
    colors = [POSITION_COLORS.get(p, ACCENT_BLUE) for p in positions]

    bars = ax.bar(positions, values, color=colors, width=0.58)
    ax.set_title("Sample Distribution per Gaze Zone", color=TEXT_LIGHT, pad=12)
    ax.set_ylabel("Samples")
    ax.set_xlabel("Zone")
    ax.grid(axis="y", alpha=0.25)

    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            f"{v:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT_LIGHT,
            fontweight="bold",
        )

    if values:
        avg = float(np.mean(values))
        ax.axhline(avg, color=ACCENT_BLUE, linestyle="--", alpha=0.65, label=f"Mean: {avg:.0f}")
        ax.set_ylim(0, max(values) * 1.16)
        ax.legend(loc="upper right", facecolor=CARD_DARK, edgecolor=GRID_DARK)

    fig.tight_layout()
    return fig


def generate_feature_boxplots(data: pd.DataFrame) -> Figure:
    _apply_style()
    feat_cols = trainer.select_feature_columns(data)
    n_feat = len(feat_cols)
    cols = 4
    rows = int(np.ceil(n_feat / cols))
    fig = Figure(figsize=(13.5, 3.2 * rows), facecolor=BG_DARK)

    positions = [p for p in POSITIONS if p in set(data["position"])]
    colors = [POSITION_COLORS.get(p, ACCENT_BLUE) for p in positions]

    for fi, feat in enumerate(feat_cols):
        ax = fig.add_subplot(rows, cols, fi + 1)
        feat_data = [data[data["position"] == p][feat].values for p in positions]
        bp = ax.boxplot(
            feat_data,
            tick_labels=positions,
            patch_artist=True,
            medianprops=dict(color="#ffffff", linewidth=1.6),
            whiskerprops=dict(color=TEXT_DIM),
            capprops=dict(color=TEXT_DIM),
            flierprops=dict(marker=".", markerfacecolor=RED_HEX, markersize=2.5, alpha=0.45),
        )
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.70)
        ax.set_title(feat.replace("_", " ").title(), fontsize=9.5, color=TEXT_LIGHT)
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Feature Distributions Across Gaze Zones", fontsize=13, fontweight="bold", color=ACCENT_BLUE)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def generate_feature_importance(data: pd.DataFrame) -> Figure:
    """Rank features by Fisher discriminability ratio across the 6 gaze zones."""
    _apply_style()
    feat_cols = trainer.select_feature_columns(data)
    positions = [p for p in POSITIONS if p in set(data["position"])]

    scores: list[tuple[str, float]] = []
    for feat in feat_cols:
        vals = data[feat].values
        grand_mean = float(np.mean(vals))
        groups = [data[data["position"] == p][feat].values for p in positions]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            scores.append((feat, 0.0))
            continue
        b_var = float(np.mean([(np.mean(g) - grand_mean) ** 2 for g in groups]))
        w_var = float(np.mean([np.var(g) for g in groups]))
        scores.append((feat, b_var / w_var if w_var > 1e-8 else 0.0))

    scores.sort(key=lambda x: x[1])
    labels = [s[0].replace("_", " ").title() for s in scores]
    vals = [s[1] for s in scores]
    total = sum(vals) or 1.0
    pcts = [v / total * 100.0 for v in vals]

    fig = Figure(figsize=(8.5, 4.6), facecolor=BG_DARK)
    ax = fig.add_subplot(111)
    bar_colors = [ACCENT_GREEN if p >= 15 else ACCENT_BLUE for p in pcts]
    bars = ax.barh(labels, pcts, color=bar_colors, height=0.6)
    ax.set_title("Feature Importance (Fisher Discriminability Share)", color=TEXT_LIGHT, pad=10)
    ax.set_xlabel("Relative Importance (%)")
    ax.set_xlim(0, max(pcts) * 1.22 if pcts else 100)
    ax.grid(axis="x", alpha=0.25)

    for bar, pct in zip(bars, pcts):
        ax.text(
            bar.get_width() + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}%",
            va="center",
            fontsize=8.5,
            color=TEXT_LIGHT,
        )

    fig.tight_layout()
    return fig


def generate_gaze_area_map(data: pd.DataFrame) -> Figure:
    """2D Gaze cluster map using pupil_x (horizontal) and iris_y_rel (vertical)."""
    _apply_style()
    fig = Figure(figsize=(8.5, 5.4), facecolor=BG_DARK)
    ax = fig.add_subplot(111)

    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.06, 1.06)
    ax.add_patch(
        plt.Rectangle((0, 0), 1.0, 1.0, fill=False, edgecolor=TEXT_DIM, linewidth=1.8, linestyle="--")
    )

    expected = {
        "TL": (0.14, 0.16),
        "TM": (0.50, 0.16),
        "TR": (0.86, 0.16),
        "BL": (0.14, 0.84),
        "BM": (0.50, 0.84),
        "BR": (0.86, 0.84),
    }
    for pos, (ex, ey) in expected.items():
        ax.plot(ex, ey, "x", color=TEXT_DIM, markersize=12, markeredgewidth=1.8, alpha=0.45)

    all_px = (data["left_pupil_x"].values + data["right_pupil_x"].values) * 0.5
    px_min, px_max = np.percentile(all_px, [2, 98])

    # Prefer iris_y_rel (much cleaner vertical separation than eyelid vert_ratio)
    if "left_iris_y_rel" in data.columns and "right_iris_y_rel" in data.columns:
        v_col_l, v_col_r = "left_iris_y_rel", "right_iris_y_rel"
        y_label = "Vertical Gaze (Iris Y Relative · Top → Bottom)"
    else:
        v_col_l, v_col_r = "left_vert_ratio", "right_vert_ratio"
        y_label = "Vertical Gaze (Eyelid Ratio · Top → Bottom)"

    all_vy = (data[v_col_l].values + data[v_col_r].values) * 0.5
    vy_min, vy_max = np.percentile(all_vy, [2, 98])

    for pos in POSITIONS:
        grp = data[data["position"] == pos]
        if len(grp) < 3:
            continue
        px = (grp["left_pupil_x"].values + grp["right_pupil_x"].values) * 0.5
        vy = (grp[v_col_l].values + grp[v_col_r].values) * 0.5
        norm_x = np.clip((px - px_min) / max(px_max - px_min, 1e-4), 0.0, 1.0)
        norm_y = np.clip((vy - vy_min) / max(vy_max - vy_min, 1e-4), 0.0, 1.0)
        col = POSITION_COLORS.get(pos, ACCENT_BLUE)
        ax.scatter(norm_x, norm_y, c=col, alpha=0.14, s=7, edgecolors="none")
        cx, cy = float(np.mean(norm_x)), float(np.mean(norm_y))
        ax.scatter([cx], [cy], c=col, s=260, edgecolors="#ffffff", linewidths=1.8, zorder=10)
        ax.annotate(
            pos,
            (cx, cy),
            fontsize=9.5,
            fontweight="bold",
            ha="center",
            va="center",
            color="#06080e",
            zorder=11,
        )

    ax.set_title("Gaze Area Map — Cluster Centroids per Zone", color=ACCENT_BLUE, pad=10)
    ax.set_xlabel("Horizontal Gaze (Left → Right)")
    ax.set_ylabel(y_label)
    ax.invert_yaxis()
    ax.grid(alpha=0.15)
    fig.tight_layout()
    return fig


def generate_model_comparison(results: list[dict[str, Any]]) -> Figure:
    _apply_style()
    fig = Figure(figsize=(8.8, 4.4), facecolor=BG_DARK)
    ax = fig.add_subplot(111)

    names = [r.get("short", r["key"]) for r in results]
    holdout = [r.get("holdout_accuracy", r["accuracy"]) for r in results]
    cv_acc = [r.get("cv_accuracy", r["accuracy"]) for r in results]
    has_group = any(r.get("group_cv_accuracy") is not None for r in results)

    x = np.arange(len(names))
    if has_group:
        w = 0.26
        g_acc = [r.get("group_cv_accuracy") or 0.0 for r in results]
        b1 = ax.bar(x - w, holdout, w, label="Holdout", color=ACCENT_GREEN, alpha=0.9)
        b2 = ax.bar(x, cv_acc, w, label="Stratified CV", color=ACCENT_BLUE, alpha=0.8)
        b3 = ax.bar(x + w, g_acc, w, label="Cross-Session CV", color="#a78bfa", alpha=0.85)
        bar_groups = [(b1, holdout, ACCENT_GREEN), (b2, cv_acc, ACCENT_BLUE), (b3, g_acc, "#a78bfa")]
    else:
        w = 0.34
        b1 = ax.bar(x - w / 2, holdout, w, label="Holdout", color=ACCENT_GREEN, alpha=0.9)
        b2 = ax.bar(x + w / 2, cv_acc, w, label="Stratified CV", color=ACCENT_BLUE, alpha=0.8)
        bar_groups = [(b1, holdout, ACCENT_GREEN), (b2, cv_acc, ACCENT_BLUE)]

    ax.set_title("Model Accuracy Comparison", color=TEXT_LIGHT, pad=28)
    ax.set_ylabel("Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5, color=TEXT_LIGHT)
    ax.set_ylim(0, 1.15)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3 if has_group else 2,
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.25)

    for bars, vals, col in bar_groups:
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.015,
                    f"{v:.1%}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color=col,
                    fontweight="bold",
                )

    fig.tight_layout()
    return fig


def _compute_holdout_predictions(
    data: pd.DataFrame, best_result: dict[str, Any], test_split: float = 0.20
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    feat_cols = trainer.select_feature_columns(data)
    clean = trainer.clean_data(data, feature_cols=feat_cols)
    X = clean[feat_cols].values
    y = clean["position"].values

    test_split = max(0.05, min(0.50, float(test_split)))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, stratify=y, random_state=42
    )
    cfg = trainer.MODEL_CONFIGS[best_result["key"]]
    pipe = cfg["pipeline"]()
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    labels = [p for p in POSITIONS if p in set(y)]
    return y_test, y_pred, labels


def generate_confusion_matrix_from_preds(
    y_test: np.ndarray, y_pred: np.ndarray, labels: list[str], model_name: str
) -> Figure:
    _apply_style()
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    fig = Figure(figsize=(7.2, 5.6), facecolor=BG_DARK)
    ax = fig.add_subplot(111)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=10, color=TEXT_LIGHT)
    ax.set_yticklabels(labels, fontsize=10, color=TEXT_LIGHT)
    ax.set_xlabel("Predicted Zone")
    ax.set_ylabel("Actual Zone")
    ax.set_title(f"Confusion Matrix — {model_name}", color=ACCENT_BLUE, pad=10)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(cm[i, j])
            pct = float(cm_norm[i, j])
            # Guaranteed high contrast on both dark and bright cells
            txt_color = "#ffffff" if pct >= 0.45 else "#0f172a"
            ax.text(
                j,
                i,
                f"{val}\n({pct:.0%})",
                ha="center",
                va="center",
                fontsize=9,
                color=txt_color,
                fontweight="bold" if i == j else "normal",
            )

    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Recall", color=TEXT_LIGHT)
    cbar.ax.yaxis.set_tick_params(color=TEXT_DIM)
    plt.setp(cbar.ax.get_yticklabels(), color=TEXT_DIM)
    fig.tight_layout()
    return fig


def generate_per_position_accuracy_from_preds(
    y_test: np.ndarray, y_pred: np.ndarray, labels: list[str], model_name: str
) -> Figure:
    _apply_style()
    accs = [
        float((y_pred[y_test == p] == p).mean()) if (y_test == p).sum() > 0 else 0.0
        for p in labels
    ]
    colors = [POSITION_COLORS.get(p, ACCENT_BLUE) for p in labels]

    fig = Figure(figsize=(8.2, 4.2), facecolor=BG_DARK)
    ax = fig.add_subplot(111)
    bars = ax.barh(labels, accs, color=colors, height=0.52)
    ax.set_xlim(0, 1.14)
    ax.set_title(f"Per-Zone Accuracy — {model_name}", color=TEXT_LIGHT, pad=10)
    ax.set_xlabel("Accuracy")
    ax.grid(axis="x", alpha=0.25)

    for bar, v in zip(bars, accs):
        ax.text(
            bar.get_width() + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1%}",
            va="center",
            fontsize=9.5,
            color=TEXT_LIGHT,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def generate_all_insights(
    data: pd.DataFrame,
    results: list[dict[str, Any]],
    test_split: float = 0.20,
) -> list[tuple[str, Figure]]:
    """Build all insight charts efficiently (single holdout fit)."""
    charts: list[tuple[str, Figure]] = []
    if data.empty:
        return charts

    if results:
        charts.append(("Model Comparison", generate_model_comparison(results)))

    best = results[0] if results else None
    if best and len(data) >= 30:
        try:
            y_test, y_pred, labels = _compute_holdout_predictions(data, best, test_split=test_split)
            charts.append((
                "Confusion Matrix",
                generate_confusion_matrix_from_preds(y_test, y_pred, labels, best["name"]),
            ))
            charts.append((
                "Per-Zone Accuracy",
                generate_per_position_accuracy_from_preds(y_test, y_pred, labels, best["name"]),
            ))
        except Exception:
            pass

    charts.append(("Gaze Area Map", generate_gaze_area_map(data)))
    charts.append(("Feature Importance", generate_feature_importance(data)))
    charts.append(("Sample Distribution", generate_sample_distribution(data)))
    charts.append(("Feature Distributions", generate_feature_boxplots(data)))
    return charts


def export_pdf_report(
    charts: list[tuple[str, Figure]],
    results: list[dict[str, Any]],
    data: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Export all generated insights and a summary cover to a multi-page PDF."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    feat_cols = trainer.select_feature_columns(data) if not data.empty else []

    with PdfPages(str(out)) as pdf:
        fig_cover = Figure(figsize=(11, 8.5), facecolor=BG_DARK)
        fig_cover.text(0.5, 0.68, "OptiType v8.0", fontsize=30, ha="center", fontweight="bold", color=ACCENT_BLUE)
        fig_cover.text(0.5, 0.59, "Training Insights & Evaluation Report", fontsize=19, ha="center", color=TEXT_LIGHT)
        fig_cover.text(0.5, 0.50, datetime.now().strftime("%Y-%m-%d  %H:%M"), fontsize=11, ha="center", color=TEXT_DIM)

        best = results[0] if results else None
        lines = [
            f"Total Samples: {len(data):,}",
            f"Gaze Zones: {len(data['position'].unique()) if not data.empty else 0}",
            f"Features Used: {len(feat_cols)}",
        ]
        if best:
            lines.append(f"Best Model: {best['name']}")
            lines.append(f"Holdout Accuracy: {best.get('holdout_accuracy', best['accuracy']):.2%}")
            lines.append(f"Stratified CV Accuracy: {best.get('cv_accuracy', best['accuracy']):.2%}")
            if best.get("group_cv_accuracy") is not None:
                lines.append(f"Cross-Session CV Accuracy: {best['group_cv_accuracy']:.2%}")

        for idx, line in enumerate(lines):
            fig_cover.text(0.5, 0.40 - idx * 0.04, line, fontsize=11.5, ha="center", color=TEXT_LIGHT)

        fig_cover.text(0.5, 0.06, "OptiType · Developed by Mohamed Alzarzour", fontsize=9.5, ha="center", color=TEXT_DIM)
        pdf.savefig(fig_cover, facecolor=BG_DARK)

        for _, fig in charts:
            pdf.savefig(fig, facecolor=fig.get_facecolor())

    return out
