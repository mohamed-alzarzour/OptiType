"""Unit tests for ML training, fixed SessionEvaluator, insights PDF, and creator store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from optitype.core.features import ALL_FEATURE_NAMES, BASE_FEATURE_NAMES, POSITIONS
from optitype.ml import creator_store, evaluator, insights, trainer
from optitype.paths import ensure_user_dirs, get_default_dataset_path


def _synthetic_dataset(n_per_zone: int = 25, include_pose: bool = False, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centers = {
        "TL": (0.20, 0.25, 0.24, -0.07),
        "TM": (0.50, 0.25, 0.24, -0.07),
        "TR": (0.80, 0.25, 0.24, -0.07),
        "BL": (0.20, 0.65, 0.18, -0.02),
        "BM": (0.50, 0.65, 0.18, -0.02),
        "BR": (0.80, 0.65, 0.18, -0.02),
    }
    rows = []
    for pos in POSITIONS:
        px, vr, ear, iyr = centers[pos]
        for i in range(n_per_zone):
            row = {
                "position": pos,
                "timestamp": f"2026-06-01T12:00:{i:02d}",
                "left_pupil_x": px + rng.normal(0, 0.02),
                "right_pupil_x": px + 0.04 + rng.normal(0, 0.02),
                "left_vert_ratio": vr + rng.normal(0, 0.02),
                "right_vert_ratio": vr + rng.normal(0, 0.02),
                "left_ear": ear + rng.normal(0, 0.01),
                "right_ear": ear + rng.normal(0, 0.01),
                "left_iris_y_rel": iyr + rng.normal(0, 0.005),
                "right_iris_y_rel": iyr + rng.normal(0, 0.005),
                "session_id": f"sess_{i % 3}",
            }
            if include_pose:
                row["head_yaw"] = float(rng.normal(0, 0.05))
                row["head_pitch"] = float(rng.normal(0, 0.05))
                row["head_roll"] = float(rng.normal(0, 0.03))
            rows.append(row)
    return pd.DataFrame(rows)


def test_trainer_8_and_11_features_and_corrupt_pickle_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTITYPE_DATA_DIR", str(tmp_path))
    ensure_user_dirs()

    # 8-feature dataset
    df8 = _synthetic_dataset(n_per_zone=24, include_pose=False)
    df8.to_csv(get_default_dataset_path(), index=False)
    assert trainer.select_feature_columns(df8) == BASE_FEATURE_NAMES

    results = trainer.train_all_models(df8, cv_folds=3)
    assert len(results) == 5
    assert results[0]["accuracy"] >= 0.90
    assert results[0]["group_cv_accuracy"] is not None
    trainer.save_all_models(results)

    # Switch model works cleanly
    sw = trainer.switch_model("SVM")
    assert sw is not None
    assert sw["model_key"] == "SVM"

    # Corrupt current_model.pkl + default_model.pkl -> auto-rebuild recovers without crashing!
    trainer.current_model_path().write_bytes(b"corrupted-pickle-bytes")
    trainer.default_model_path().write_bytes(b"corrupted-pickle-bytes")
    recovered = trainer.load_model(auto_rebuild=True)
    assert recovered is not None
    assert recovered["accuracy"] >= 0.90

    # 11-feature dataset with head pose
    df11 = _synthetic_dataset(n_per_zone=24, include_pose=True)
    assert trainer.select_feature_columns(df11, prefer_head_pose=True) == ALL_FEATURE_NAMES


def test_session_evaluator_computes_real_accuracy_impact(tmp_path, monkeypatch):
    """Regression test for the v7 3-vs-4 tuple unpack bug in session_evaluator."""
    monkeypatch.setenv("OPTITYPE_DATA_DIR", str(tmp_path))
    ensure_user_dirs()

    base_df = _synthetic_dataset(n_per_zone=20, seed=1)
    base_df.to_csv(get_default_dataset_path(), index=False)

    new_sess = _synthetic_dataset(n_per_zone=15, seed=99)
    sess_path = tmp_path / "new_session.csv"
    new_sess.to_csv(sess_path, index=False)

    report = evaluator.evaluate_session(sess_path, compute_impact=True, eval_model_key="SVM")
    assert report["samples"] == 90
    assert report["recommendation"] == "KEEP"
    assert report["quality_score"] > 0.70
    # Critically: accuracy_before and accuracy_after MUST be non-zero real numbers!
    assert report["accuracy_before"] > 0.80
    assert report["accuracy_after"] > 0.80


def test_insights_charts_and_pdf_export(tmp_path):
    df = _synthetic_dataset(n_per_zone=22)
    results = trainer.train_all_models(df, cv_folds=3)
    charts = insights.generate_all_insights(df, results, test_split=0.20)
    assert len(charts) == 7

    pdf_out = tmp_path / "report.pdf"
    insights.export_pdf_report(charts, results, df, pdf_out)
    assert pdf_out.exists()
    assert pdf_out.stat().st_size > 10_000


def test_creator_store_dedup_and_safe_username(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTITYPE_DATA_DIR", str(tmp_path))
    ensure_user_dirs()

    assert creator_store.safe_username("!!!") == "participant"
    assert creator_store.safe_username("Subject 01") == "subject_01"

    rep = {"samples": 60, "per_position": {"TL": 10}, "quality_score": 0.9, "outlier_pct": 2.0, "outlier_count": 1}
    creator_store.add_session_record("Subject 01", "s1.csv", rep, True)
    creator_store.add_session_record("subject_01", "s2.csv", rep, True)
    users = creator_store.load_users()["users"]
    # Deduped by slug -> only 1 participant entry with 2 sessions
    assert len(users) == 1
    assert len(users[0]["sessions"]) == 2
