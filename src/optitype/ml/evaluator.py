"""
Session Quality Evaluator — OptiType v8.0
=========================================
Single source of truth used by BOTH Improve Accuracy and Default Model Creator.
Fixes the v7 tuple-unpacking bug so real accuracy_before, accuracy_after, and
accuracy_delta are accurately calculated.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optitype.core.features import BASE_FEATURE_NAMES, POSITIONS
from optitype.ml import trainer

logger = logging.getLogger(__name__)


def evaluate_session(
    session_path: str | Path,
    compute_impact: bool = True,
    eval_model_key: str | None = "SVM",
) -> dict[str, Any]:
    """
    Evaluate a collected CSV session using composite quality metrics:
      - Inter-position separation (Fisher ratio, weight 0.40)
      - Intra-position tightness (coefficient of variation, weight 0.30)
      - Position sample balance (min/max count ratio, weight 0.15)
      - Outlier ratio (>2.5σ per feature per zone, weight 0.15)
    Optionally computes true accuracy_before / accuracy_after / accuracy_delta.
    """
    df = pd.read_csv(session_path)
    df = df[df["position"].isin(POSITIONS)]
    feat_cols = trainer.select_feature_columns(df, prefer_head_pose=False)
    df = df.dropna(subset=BASE_FEATURE_NAMES)

    result: dict[str, Any] = {
        "samples": len(df),
        "per_position": {p: int((df["position"] == p).sum()) for p in POSITIONS},
    }

    if len(df) < 12:
        result.update({
            "quality_score": 0.0,
            "consistency": 0.0,
            "separation": 0.0,
            "tightness": 0.0,
            "balance": 0.0,
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "accuracy_before": 0.0,
            "accuracy_after": 0.0,
            "accuracy_delta": 0.0,
            "recommendation": "DELETE",
            "reason": "Too few samples (need at least 12).",
        })
        return result

    X = df[feat_cols].values
    positions_present = sorted(df["position"].unique())

    # 1. Inter-Position Separation (Fisher Ratio)
    fisher_ratios: list[float] = []
    for fi, feat in enumerate(feat_cols):
        groups = [df[df["position"] == p][feat].values for p in positions_present]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            continue
        grand_mean = float(np.mean(X[:, fi]))
        between_var = float(np.mean([(np.mean(g) - grand_mean) ** 2 for g in groups]))
        within_var = float(np.mean([np.var(g) for g in groups]))
        fisher_ratios.append(between_var / within_var if within_var > 1e-8 else 10.0)

    avg_fisher = float(np.mean(fisher_ratios)) if fisher_ratios else 0.0
    separation_score = min(1.0, max(0.0, avg_fisher / 2.0))

    # 2. Intra-Position Tightness
    cv_values: list[float] = []
    for p in positions_present:
        grp = df[df["position"] == p][feat_cols].values
        if len(grp) < 3:
            continue
        stds = np.std(grp, axis=0)
        means = np.abs(np.mean(grp, axis=0))
        for s, m in zip(stds, means):
            if m > 1e-6:
                cv_values.append(float(s / m))

    avg_cv = float(np.mean(cv_values)) if cv_values else 1.0
    tightness_score = min(1.0, max(0.0, 1.0 - (avg_cv - 0.05) / 0.45))

    # 3. Position Balance (penalize missing zones too)
    counts = [int((df["position"] == p).sum()) for p in POSITIONS]
    max_c = max(counts) if counts else 0
    balance_score = (min(counts) / max_c) if max_c > 0 else 0.0

    # 4. Outlier Ratio (>2.5σ)
    outlier_mask = pd.Series(False, index=df.index)
    for pos in positions_present:
        grp = df[df["position"] == pos]
        if len(grp) < 4:
            continue
        for feat in feat_cols:
            mean = grp[feat].mean()
            std = grp[feat].std()
            if pd.notna(std) and std > 0.001:
                mask = (grp[feat] - mean).abs() > 2.5 * std
                outlier_mask.loc[mask[mask].index] = True

    outlier_count = int(outlier_mask.sum())
    outlier_pct = round(outlier_count / len(df) * 100.0, 1) if len(df) > 0 else 0.0
    outlier_score = min(1.0, max(0.0, 1.0 - outlier_pct / 15.0))

    quality = (
        0.40 * separation_score
        + 0.30 * tightness_score
        + 0.15 * balance_score
        + 0.15 * outlier_score
    )

    result.update({
        "quality_score": round(quality, 3),
        "consistency": round(quality, 3),
        "separation": round(separation_score, 3),
        "tightness": round(tightness_score, 3),
        "balance": round(balance_score, 3),
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "accuracy_before": 0.0,
        "accuracy_after": 0.0,
        "accuracy_delta": 0.0,
    })

    # 5. Real Model Accuracy Impact (FIXED 4-tuple unpack!)
    if compute_impact:
        try:
            data_without = trainer.assemble_dataset()
            if len(data_without) >= 30:
                _, acc_before, _, _ = trainer.train_on_data(
                    data_without, model_key=eval_model_key, prefer_head_pose=False
                )
            else:
                acc_before = 0.0

            data_with = trainer.assemble_dataset(include_session=session_path)
            if len(data_with) >= 30:
                _, acc_after, _, _ = trainer.train_on_data(
                    data_with, model_key=eval_model_key, prefer_head_pose=False
                )
            else:
                acc_after = acc_before

            result["accuracy_before"] = round(float(acc_before), 4)
            result["accuracy_after"] = round(float(acc_after), 4)
            result["accuracy_delta"] = round(float(acc_after - acc_before), 4)
        except Exception as exc:
            logger.warning("Impact evaluation failed: %s", exc)

    # 6. Recommendation
    if quality < 0.40 or separation_score < 0.20 or result["accuracy_delta"] < -0.025:
        result["recommendation"] = "DELETE"
        reasons: list[str] = []
        if separation_score < 0.20:
            reasons.append(f"positions overlap (sep={separation_score:.0%})")
        if tightness_score < 0.30:
            reasons.append(f"noisy gaze (tight={tightness_score:.0%})")
        if balance_score < 0.50:
            reasons.append(f"unbalanced zones ({min(counts)}–{max_c})")
        if result["accuracy_delta"] < -0.025:
            reasons.append(f"hurts accuracy ({result['accuracy_delta']:+.1%})")
        if outlier_pct > 15:
            reasons.append(f"high outliers ({outlier_pct:.0f}%)")
        result["reason"] = "Issues: " + ", ".join(reasons) if reasons else "Low overall quality"
    else:
        result["recommendation"] = "KEEP"
        result["reason"] = (
            f"Quality {quality:.0%} · Separation {separation_score:.0%} · "
            f"Tightness {tightness_score:.0%}"
        )

    return result
