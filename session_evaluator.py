"""
Session Evaluator — OptiType
=====================================================
Evaluates quality of a collected data session using composite metrics:
- Inter-position separation (Fisher ratio)
- Intra-position tightness
- Position balance
- Outlier ratio
"""

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, POSITIONS
import train_model


def evaluate_session(session_path):
    """
    Evaluate a data session's quality using composite metrics.

    Returns dict with:
        samples: total sample count
        per_position: dict of counts per position
        quality_score: composite quality (0-1)
        separation: inter-position Fisher ratio score
        tightness: intra-position consistency score
        balance: position sample balance score
        outlier_count, outlier_pct
        accuracy_before: model accuracy without this session
        accuracy_after: model accuracy with this session
        accuracy_delta: change in accuracy
        recommendation: 'KEEP' or 'DELETE'
        reason: explanation text
    """
    df = pd.read_csv(session_path)
    df = df[df['position'].isin(POSITIONS)]
    df = df.dropna(subset=FEATURE_NAMES)

    result = {
        'samples': len(df),
        'per_position': df['position'].value_counts().to_dict(),
    }

    if len(df) < 12:
        result.update({
            'quality_score': 0, 'consistency': 0,
            'separation': 0, 'tightness': 0, 'balance': 0,
            'outlier_count': 0, 'outlier_pct': 0,
            'accuracy_before': 0, 'accuracy_after': 0, 'accuracy_delta': 0,
            'recommendation': 'DELETE',
            'reason': 'Too few samples (need at least 12)',
        })
        return result

    X = df[FEATURE_NAMES].values
    y = df['position'].values
    positions_present = sorted(df['position'].unique())

    # ── 1. Inter-Position Separation (Fisher Ratio) ──
    fisher_ratios = []
    for fi, feat in enumerate(FEATURE_NAMES):
        groups = [df[df['position'] == p][feat].values for p in positions_present]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            continue
        grand_mean = np.mean(X[:, fi])
        between_var = np.mean([(np.mean(g) - grand_mean) ** 2 for g in groups])
        within_var = np.mean([np.var(g) for g in groups])
        if within_var > 1e-8:
            fisher_ratios.append(between_var / within_var)
        else:
            fisher_ratios.append(10.0)

    avg_fisher = np.mean(fisher_ratios) if fisher_ratios else 0
    separation_score = min(1.0, max(0.0, avg_fisher / 2.0))

    # ── 2. Intra-Position Tightness ──
    cv_per_position = []
    for p in positions_present:
        grp = df[df['position'] == p][FEATURE_NAMES].values
        if len(grp) < 3:
            continue
        stds = np.std(grp, axis=0)
        means = np.abs(np.mean(grp, axis=0))
        for s, m in zip(stds, means):
            if m > 1e-6:
                cv_per_position.append(s / m)

    avg_cv = np.mean(cv_per_position) if cv_per_position else 1.0
    tightness_score = min(1.0, max(0.0, 1.0 - (avg_cv - 0.05) / 0.45))

    # ── 3. Position Balance ──
    counts = [len(df[df['position'] == p]) for p in positions_present]
    if counts and max(counts) > 0:
        balance_score = min(counts) / max(counts)
    else:
        balance_score = 0

    # ── 4. Outlier Ratio ──
    outlier_mask = pd.Series(False, index=df.index)
    for pos in positions_present:
        grp = df[df['position'] == pos]
        if len(grp) < 4:
            continue
        for feat in FEATURE_NAMES:
            mean = grp[feat].mean()
            std = grp[feat].std()
            if std > 0.001:
                mask = (grp[feat] - mean).abs() > 2.5 * std
                outlier_mask.loc[mask[mask].index] = True

    outlier_count = int(outlier_mask.sum())
    outlier_pct = round(outlier_count / len(df) * 100, 1) if len(df) > 0 else 0
    outlier_score = min(1.0, max(0.0, 1.0 - outlier_pct / 15.0))

    # ── Composite Quality Score ──
    quality = (
        0.40 * separation_score +
        0.30 * tightness_score +
        0.15 * balance_score +
        0.15 * outlier_score
    )

    result['quality_score'] = round(quality, 3)
    result['consistency'] = round(quality, 3)  # backward compatibility
    result['separation'] = round(separation_score, 3)
    result['tightness'] = round(tightness_score, 3)
    result['balance'] = round(balance_score, 3)
    result['outlier_count'] = outlier_count
    result['outlier_pct'] = outlier_pct

    # ── Impact Prediction ──
    try:
        data_without = train_model.assemble_dataset()
        if len(data_without) >= 30:
            _, acc_before, _ = train_model.train_on_data(data_without)
        else:
            acc_before = 0

        data_with = train_model.assemble_dataset(include_session=session_path)
        if len(data_with) >= 30:
            _, acc_after, _ = train_model.train_on_data(data_with)
        else:
            acc_after = acc_before

        result['accuracy_before'] = round(acc_before, 4)
        result['accuracy_after'] = round(acc_after, 4)
        result['accuracy_delta'] = round(acc_after - acc_before, 4)
    except:
        result['accuracy_before'] = 0
        result['accuracy_after'] = 0
        result['accuracy_delta'] = 0

    # ── Recommendation ──
    if quality < 0.40 or separation_score < 0.20 or result['accuracy_delta'] < -0.02:
        result['recommendation'] = 'DELETE'
        reasons = []
        if separation_score < 0.20:
            reasons.append(f"positions not distinct (sep={separation_score:.0%})")
        if tightness_score < 0.30:
            reasons.append(f"noisy data (tight={tightness_score:.0%})")
        if result['accuracy_delta'] < -0.02:
            reasons.append(f"hurts accuracy ({result['accuracy_delta']:+.1%})")
        if outlier_pct > 15:
            reasons.append(f"too many outliers ({outlier_pct:.0f}%)")
        result['reason'] = "Issues: " + ", ".join(reasons) if reasons else "Low overall quality"
    else:
        result['recommendation'] = 'KEEP'
        result['reason'] = f"Quality: {quality:.0%} (sep={separation_score:.0%}, tight={tightness_score:.0%})"

    return result
