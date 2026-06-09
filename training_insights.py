"""
Training Insights — OptiType
=====================================================
Generates visualizations and reports for model training results.
Uses matplotlib for chart generation, displayed in OpenCV windows.
"""

import os
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from datetime import datetime

from features import FEATURE_NAMES, POSITIONS


# ── Color Theme (matching app dark UI) ──
BG_COLOR = '#0F1117'
CARD_COLOR = '#1A1D27'
ACCENT_HEX = '#7C5CFF'
GREEN_HEX = '#2ECC71'
TEXT_HEX = '#C8CCD4'
DIM_HEX = '#6B7280'
RED_HEX = '#E74C3C'
YELLOW_HEX = '#F39C12'
GRID_COLOR = '#2A2D37'

POSITION_COLORS = {
    'TL': '#FF6B6B', 'TM': '#FFD93D', 'TR': '#6BCB77',
    'BL': '#4D96FF', 'BM': '#9B59B6', 'BR': '#E67E22',
}


def _setup_figure_style():
    """Apply dark theme to matplotlib."""
    plt.rcParams.update({
        'figure.facecolor': BG_COLOR,
        'axes.facecolor': CARD_COLOR,
        'axes.edgecolor': GRID_COLOR,
        'axes.labelcolor': TEXT_HEX,
        'text.color': TEXT_HEX,
        'xtick.color': DIM_HEX,
        'ytick.color': DIM_HEX,
        'grid.color': GRID_COLOR,
        'grid.alpha': 0.3,
        'font.size': 10,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
    })


def fig_to_cv2(fig, dpi=100):
    """Convert matplotlib figure to OpenCV BGR image."""
    import cv2
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor(), edgecolor='none')
    buf.seek(0)
    img_array = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    buf.close()
    return img


def generate_sample_distribution(data):
    """Bar chart: sample count per position."""
    _setup_figure_style()
    fig, ax = plt.subplots(figsize=(8, 4))

    counts = data['position'].value_counts()
    positions = [p for p in POSITIONS if p in counts.index]
    values = [counts.get(p, 0) for p in positions]
    colors = [POSITION_COLORS.get(p, ACCENT_HEX) for p in positions]

    bars = ax.bar(positions, values, color=colors, edgecolor='none', width=0.6)
    ax.set_title('Sample Distribution per Position')
    ax.set_ylabel('Samples')
    ax.set_xlabel('Position')
    ax.grid(axis='y', alpha=0.2)

    # Add value labels on bars
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(v), ha='center', va='bottom', fontsize=9, color=TEXT_HEX)

    avg = np.mean(values) if values else 0
    ax.axhline(y=avg, color=ACCENT_HEX, linestyle='--', alpha=0.5, label=f'Avg: {avg:.0f}')
    ax.legend(loc='upper right', framealpha=0.3)

    plt.tight_layout()
    return fig


def generate_feature_boxplots(data):
    """Box plots showing feature distribution per position."""
    _setup_figure_style()
    n_features = len(FEATURE_NAMES)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    axes = axes.flatten()

    positions = sorted(data['position'].unique())
    colors = [POSITION_COLORS.get(p, ACCENT_HEX) for p in positions]

    for fi, feat in enumerate(FEATURE_NAMES):
        if fi >= 8:
            break
        ax = axes[fi]
        feat_data = [data[data['position'] == p][feat].values for p in positions]
        bp = ax.boxplot(feat_data, labels=positions, patch_artist=True,
                        medianprops=dict(color=GREEN_HEX, linewidth=1.5),
                        whiskerprops=dict(color=DIM_HEX),
                        capprops=dict(color=DIM_HEX),
                        flierprops=dict(marker='.', markerfacecolor=RED_HEX,
                                       markersize=3, alpha=0.5))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        ax.set_title(feat.replace('_', ' ').title(), fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(axis='y', alpha=0.15)

    # Hide unused axes
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle('Feature Distribution per Position', fontsize=14, fontweight='bold',
                 color=ACCENT_HEX, y=1.02)
    plt.tight_layout()
    return fig


def generate_gaze_area_map(data, screen_w=1366, screen_h=768):
    """Visual scatter showing average gaze region per position on a screen outline."""
    _setup_figure_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    # Draw screen outline
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.add_patch(plt.Rectangle((0, 0), 1.0, 1.0, fill=False,
                                edgecolor=DIM_HEX, linewidth=2, linestyle='--'))

    # Expected position zones (normalized)
    expected = {
        'TL': (0.08, 0.08), 'TM': (0.50, 0.08), 'TR': (0.92, 0.08),
        'BL': (0.08, 0.92), 'BM': (0.50, 0.92), 'BR': (0.92, 0.92),
    }

    # Plot expected positions as X markers
    for pos, (ex, ey) in expected.items():
        ax.plot(ex, ey, 'x', color=DIM_HEX, markersize=15, markeredgewidth=2, alpha=0.4)
        ax.annotate(f'{pos}\n(expected)', (ex, ey), fontsize=7, ha='center',
                    va='center', color=DIM_HEX, alpha=0.5,
                    xytext=(0, -18), textcoords='offset points')

    # Plot actual gaze centroids using pupil features
    if 'left_pupil_x' in FEATURE_NAMES and 'right_pupil_x' in FEATURE_NAMES:
        for pos in POSITIONS:
            grp = data[data['position'] == pos]
            if len(grp) < 3:
                continue

            # Use pupil_x for horizontal, vert_ratio for vertical
            pupil_x = (grp['left_pupil_x'].values + grp['right_pupil_x'].values) / 2

            # Try to get vertical signal
            if 'left_vert_ratio' in data.columns:
                vert = (grp['left_vert_ratio'].values + grp['right_vert_ratio'].values) / 2
            else:
                vert = np.ones(len(grp)) * 0.5

            # Normalize to 0-1 range
            all_px = (data['left_pupil_x'].values + data['right_pupil_x'].values) / 2
            px_min, px_max = np.percentile(all_px, [2, 98])
            norm_x = np.clip((pupil_x - px_min) / max(px_max - px_min, 0.01), 0, 1)

            if 'left_vert_ratio' in data.columns:
                all_vert = (data['left_vert_ratio'].values + data['right_vert_ratio'].values) / 2
                v_min, v_max = np.percentile(all_vert, [2, 98])
                norm_y = np.clip((vert - v_min) / max(v_max - v_min, 0.01), 0, 1)
            else:
                norm_y = np.ones(len(grp)) * 0.5

            color = POSITION_COLORS.get(pos, ACCENT_HEX)

            # Scatter individual samples (small, transparent)
            ax.scatter(norm_x, norm_y, c=color, alpha=0.08, s=5, edgecolors='none')

            # Centroid (large, bold)
            cx, cy = np.mean(norm_x), np.mean(norm_y)
            ax.scatter([cx], [cy], c=color, s=200, edgecolors='white',
                      linewidths=1.5, zorder=10, label=pos)
            ax.annotate(pos, (cx, cy), fontsize=10, fontweight='bold',
                       ha='center', va='center', color='white', zorder=11)

    ax.set_title('Gaze Area Map — Where Users Look per Position', fontsize=13,
                 fontweight='bold', color=ACCENT_HEX)
    ax.set_xlabel('Horizontal Gaze (Left → Right)')
    ax.set_ylabel('Vertical Gaze (Top → Bottom)')
    ax.invert_yaxis()  # Top of screen = top of plot
    ax.set_aspect('equal')
    ax.grid(alpha=0.1)

    plt.tight_layout()
    return fig


def generate_model_comparison(results):
    """Bar chart comparing all model accuracies (holdout + CV)."""
    _setup_figure_style()
    fig, ax = plt.subplots(figsize=(9, 4))

    names = [r['short'] for r in results]
    holdout = [r.get('holdout_accuracy', r['accuracy']) for r in results]
    cv_acc = [r.get('cv_accuracy', r['accuracy']) for r in results]

    x = np.arange(len(names))
    width = 0.35

    bars1 = ax.bar(x - width/2, holdout, width, label='Holdout', color=GREEN_HEX, alpha=0.8)
    bars2 = ax.bar(x + width/2, cv_acc, width, label='CV', color=ACCENT_HEX, alpha=0.6)

    ax.set_title('Model Comparison — Holdout vs CV Accuracy')
    ax.set_ylabel('Accuracy')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right', framealpha=0.3)
    ax.grid(axis='y', alpha=0.2)

    # Value labels
    for bar, v in zip(bars1, holdout):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{v:.1%}', ha='center', va='bottom', fontsize=8, color=GREEN_HEX)
    for bar, v in zip(bars2, cv_acc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{v:.1%}', ha='center', va='bottom', fontsize=8, color=ACCENT_HEX)

    plt.tight_layout()
    return fig


def generate_confusion_matrix(data, best_result, test_split=0.20):
    """Confusion matrix heatmap for the best model."""
    _setup_figure_style()

    X = data[FEATURE_NAMES].values
    y = data['position'].values

    test_split = max(0.05, min(0.50, test_split))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, stratify=y, random_state=42
    )

    # Retrain on training set for honest confusion matrix
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import train_model as tm

    cfg = tm.MODEL_CONFIGS[best_result['key']]
    pipeline = cfg['pipeline']()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    labels = sorted(set(y))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(7, 5.5))

    # Normalize for color intensity
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    im = ax.imshow(cm_norm, interpolation='nearest', cmap='YlGnBu',
                   vmin=0, vmax=1, aspect='auto')

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix — {best_result["name"]}', fontweight='bold',
                 color=ACCENT_HEX)

    # Annotate cells
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i, j]
            pct = cm_norm[i, j]
            color = 'white' if pct > 0.5 else TEXT_HEX
            ax.text(j, i, f'{val}\n({pct:.0%})', ha='center', va='center',
                    fontsize=9, color=color, fontweight='bold' if i == j else 'normal')

    fig.colorbar(im, ax=ax, shrink=0.8, label='Accuracy')
    plt.tight_layout()
    return fig


def generate_per_position_accuracy(data, best_result, test_split=0.20):
    """Horizontal bar chart of per-position accuracy."""
    _setup_figure_style()

    X = data[FEATURE_NAMES].values
    y = data['position'].values

    test_split = max(0.05, min(0.50, test_split))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, stratify=y, random_state=42
    )

    import train_model as tm
    cfg = tm.MODEL_CONFIGS[best_result['key']]
    pipeline = cfg['pipeline']()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    labels = sorted(set(y))
    per_pos_acc = {}
    for pos in labels:
        mask = y_test == pos
        if mask.sum() > 0:
            per_pos_acc[pos] = (y_pred[mask] == pos).mean()
        else:
            per_pos_acc[pos] = 0

    fig, ax = plt.subplots(figsize=(8, 4))

    positions = list(per_pos_acc.keys())
    accs = list(per_pos_acc.values())
    colors = [POSITION_COLORS.get(p, ACCENT_HEX) for p in positions]

    bars = ax.barh(positions, accs, color=colors, edgecolor='none', height=0.5)
    ax.set_xlim(0, 1.1)
    ax.set_title(f'Per-Position Accuracy — {best_result["name"]}')
    ax.set_xlabel('Accuracy')
    ax.grid(axis='x', alpha=0.2)

    for bar, v in zip(bars, accs):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                f'{v:.0%}', ha='left', va='center', fontsize=10, color=TEXT_HEX)

    plt.tight_layout()
    return fig


def generate_all_insights(data, results, test_split=0.20):
    """Generate all chart figures. Returns list of (title, fig) tuples."""
    best = results[0] if results else None
    charts = []

    charts.append(('Sample Distribution', generate_sample_distribution(data)))
    charts.append(('Feature Distributions', generate_feature_boxplots(data)))
    charts.append(('Gaze Area Map', generate_gaze_area_map(data)))

    if results:
        charts.append(('Model Comparison', generate_model_comparison(results)))

    if best:
        charts.append(('Per-Position Accuracy',
                       generate_per_position_accuracy(data, best, test_split)))
        charts.append(('Confusion Matrix',
                       generate_confusion_matrix(data, best, test_split)))

    return charts


def export_pdf_report(charts, results, data, output_path):
    """Export all charts and metrics to a multi-page PDF."""
    _setup_figure_style()

    with PdfPages(output_path) as pdf:
        # Cover page
        fig_cover = plt.figure(figsize=(11, 8.5))
        fig_cover.text(0.5, 0.65, 'OptiType', fontsize=28,
                      ha='center', fontweight='bold', color=ACCENT_HEX)
        fig_cover.text(0.5, 0.55, 'Training Insights Report', fontsize=20,
                      ha='center', color=TEXT_HEX)
        fig_cover.text(0.5, 0.42, datetime.now().strftime('%Y-%m-%d  %H:%M'),
                      fontsize=12, ha='center', color=DIM_HEX)

        # Summary stats
        best = results[0] if results else None
        summary_lines = [
            f'Total Samples: {len(data):,}',
            f'Positions: {len(data["position"].unique())}',
            f'Features: {len(FEATURE_NAMES)}',
        ]
        if best:
            summary_lines.extend([
                f'Best Model: {best["name"]}',
                f'Holdout Accuracy: {best.get("holdout_accuracy", best["accuracy"]):.1%}',
                f'CV Accuracy: {best.get("cv_accuracy", best["accuracy"]):.1%}',
            ])
        for i, line in enumerate(summary_lines):
            fig_cover.text(0.5, 0.32 - i * 0.04, line, fontsize=11,
                          ha='center', color=DIM_HEX)

        fig_cover.text(0.5, 0.05, 'by Mohamed Alzarzour', fontsize=9,
                      ha='center', color=DIM_HEX, alpha=0.5)
        pdf.savefig(fig_cover, facecolor=BG_COLOR)
        plt.close(fig_cover)

        # Chart pages
        for title, fig in charts:
            pdf.savefig(fig, facecolor=fig.get_facecolor())
            plt.close(fig)

        # Model comparison table page
        if results:
            fig_table = plt.figure(figsize=(11, 6))
            ax = fig_table.add_subplot(111)
            ax.axis('off')
            ax.set_title('Detailed Model Comparison', fontsize=16,
                        fontweight='bold', color=ACCENT_HEX, pad=20)

            headers = ['Model', 'Holdout', 'CV', 'Samples', 'Train', 'Test']
            rows = []
            for r in results:
                rows.append([
                    r['name'],
                    f'{r.get("holdout_accuracy", r["accuracy"]):.2%}',
                    f'{r.get("cv_accuracy", r["accuracy"]):.2%}',
                    str(r.get('n_samples', '—')),
                    str(r.get('n_train', '—')),
                    str(r.get('n_test', '—')),
                ])

            table = ax.table(cellText=rows, colLabels=headers,
                           cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.8)

            for key, cell in table.get_celld().items():
                cell.set_edgecolor(GRID_COLOR)
                if key[0] == 0:  # Header
                    cell.set_facecolor(ACCENT_HEX)
                    cell.set_text_props(color='white', fontweight='bold')
                elif key[0] == 1:  # Best model
                    cell.set_facecolor('#1a3a2a')
                    cell.set_text_props(color=GREEN_HEX)
                else:
                    cell.set_facecolor(CARD_COLOR)
                    cell.set_text_props(color=TEXT_HEX)

            pdf.savefig(fig_table, facecolor=BG_COLOR)
            plt.close(fig_table)

    return output_path


def show_insights_screen(data, results, test_split=0.20):
    """Display training insights in an OpenCV window with page navigation."""
    import cv2
    from ui_theme import (Canvas, BG_DARK, CARD, BORDER, TEXT, DIM, MUTED,
                          ACCENT, GREEN, WHITE, make_fullscreen)

    print("  Generating training insights...")
    charts = generate_all_insights(data, results, test_split)

    if not charts:
        print("  No charts generated!")
        return

    # Convert all charts to CV2 images
    pages = []
    for title, fig in charts:
        img = fig_to_cv2(fig, dpi=120)
        plt.close(fig)
        pages.append((title, img))

    current_page = 0
    W, H = make_fullscreen('Training Insights')

    while True:
        c = Canvas(W, H, BG_DARK)
        c.gradient_h(0, 0, W, 2, ACCENT, GREEN)

        title, chart_img = pages[current_page]

        # Title bar
        c.text(16, 8, f"TRAINING INSIGHTS  —  {title}", ACCENT, size=14, bold=True)
        page_t = f"{current_page + 1} / {len(pages)}"
        pw, _ = c.text_size(page_t, size=13)
        c.text(W - pw - 16, 8, page_t, DIM, size=13)

        # Scale chart to fit
        ch_h, ch_w = chart_img.shape[:2]
        avail_w = W - 40
        avail_h = H - 80
        scale = min(avail_w / ch_w, avail_h / ch_h, 1.0)
        new_w = int(ch_w * scale)
        new_h = int(ch_h * scale)
        resized = cv2.resize(chart_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Center the chart
        ox = (W - new_w) // 2
        oy = 32 + (avail_h - new_h) // 2
        img = c.get_image()
        img[oy:oy+new_h, ox:ox+new_w] = resized

        # Bottom bar
        cv2.rectangle(img, (0, H - 32), (W, H), BG_DARK, -1)
        # Gradient line
        for px in range(W):
            ratio = px / max(1, W)
            b = int(ACCENT[0] * (1 - ratio) + GREEN[0] * ratio)
            g = int(ACCENT[1] * (1 - ratio) + GREEN[1] * ratio)
            r = int(ACCENT[2] * (1 - ratio) + GREEN[2] * ratio)
            img[H-32, px] = (b, g, r)

        hint = "←→: Navigate  |  S: Save PDF  |  ESC: Close"
        c2 = Canvas(W, H, (0, 0, 0))
        c2.cv_img = img
        hw, _ = c2.text_size(hint, size=12)
        c2.text((W - hw) // 2, H - 24, hint, DIM, size=12)

        cv2.imshow('Training Insights', c2.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:  # ESC
            cv2.destroyWindow('Training Insights')
            return
        elif key in (83, 3, 84, 1):  # RIGHT or DOWN
            current_page = (current_page + 1) % len(pages)
        elif key in (81, 2, 82, 0):  # LEFT or UP
            current_page = (current_page - 1) % len(pages)
        elif key == 115:  # 's' — Save PDF
            # Regenerate charts for PDF (clean copies)
            print("  Generating PDF report...")
            pdf_charts = generate_all_insights(data, results, test_split)
            default_fname = f"training_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            # Native file dialog — let user choose save location
            pdf_path = None
            try:
                import tkinter as _tk
                from tkinter import filedialog as _fd
                _root = _tk.Tk()
                _root.withdraw()
                _root.attributes('-topmost', True)
                pdf_path = _fd.asksaveasfilename(
                    title="Save Training Report",
                    defaultextension=".pdf",
                    filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
                    initialfile=default_fname,
                    initialdir=os.path.expanduser('~'),
                )
                _root.destroy()
            except Exception:
                pass
            if not pdf_path:
                continue  # User cancelled
            export_pdf_report(pdf_charts, results, data, pdf_path)
            print(f"  ✅ Report saved: {pdf_path}")

            # Flash save confirmation
            save_img = c2.get_image().copy()
            cv2.rectangle(save_img, (W//2 - 120, H//2 - 30),
                         (W//2 + 120, H//2 + 30), (30, 40, 20), -1)
            cv2.rectangle(save_img, (W//2 - 120, H//2 - 30),
                         (W//2 + 120, H//2 + 30), (46, 204, 113), 2)
            c_flash = Canvas(W, H, (0, 0, 0))
            c_flash.cv_img = save_img
            c_flash.text(W//2 - 80, H//2 - 10, "✓ PDF Saved!", (46, 204, 113),
                        size=16, bold=True)
            cv2.imshow('Training Insights', c_flash.get_image())
            cv2.waitKey(1500)
