"""
Multi-Model ML Trainer — OptiType v8.0
======================================
- Trains and compares 5 classifiers: MLP, SVM, KNN, RandomForest, GradientBoosting
- Automatically adapts between 8 core gaze features and 11 features (+ 3D head pose)
- Reports Holdout, Stratified K-Fold CV, AND Session-Grouped CV (when >=2 sessions exist)
- Version-safe model loading with automatic retrain fallback on pickle/sklearn mismatch
"""

from __future__ import annotations

import json
import logging
import pickle
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from optitype.core.features import ALL_FEATURE_NAMES, BASE_FEATURE_NAMES, POSITIONS
from optitype.paths import (
    get_default_dataset_path,
    get_history_path,
    get_model_dir,
    get_sessions_dir,
)

logger = logging.getLogger(__name__)

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "MLP": {
        "name": "Neural Network (MLP)",
        "short": "MLP",
        "pipeline": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                max_iter=500,
                early_stopping=False,
                random_state=42,
            )),
        ]),
    },
    "SVM": {
        "name": "SVM (RBF)",
        "short": "SVM",
        "pipeline": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)),
        ]),
    },
    "KNN": {
        "name": "K-Nearest Neighbors",
        "short": "KNN",
        "pipeline": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=1)),
        ]),
    },
    "RandomForest": {
        "name": "Random Forest",
        "short": "RF",
        "pipeline": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=100,
                max_depth=None,
                min_samples_split=3,
                random_state=42,
                n_jobs=1,
            )),
        ]),
    },
    "GradientBoosting": {
        "name": "Gradient Boosting",
        "short": "GB",
        "pipeline": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                random_state=42,
            )),
        ]),
    },
}

MODEL_ORDER: list[str] = ["MLP", "SVM", "KNN", "RandomForest", "GradientBoosting"]


def current_model_path() -> Path:
    return get_model_dir() / "current_model.pkl"


def default_model_path() -> Path:
    return get_model_dir() / "default_model.pkl"


def individual_model_path(model_key: str) -> Path:
    return get_model_dir() / f"model_{model_key}.pkl"


def select_feature_columns(df: pd.DataFrame, prefer_head_pose: bool = True) -> list[str]:
    """
    Use all 11 features (8 gaze + 3 head-pose) if present and complete in `df`,
    otherwise fall back gracefully to the 8 core gaze features.
    """
    if prefer_head_pose and all(c in df.columns for c in ALL_FEATURE_NAMES):
        non_null_ratio = df[ALL_FEATURE_NAMES].notna().all(axis=1).mean() if len(df) else 0.0
        if non_null_ratio >= 0.85:
            return list(ALL_FEATURE_NAMES)
    return list(BASE_FEATURE_NAMES)


# ==============================================================================
# History I/O
# ==============================================================================
def load_history() -> dict[str, Any]:
    hp = get_history_path()
    if hp.exists():
        try:
            with hp.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("base_samples", 0)
                data.setdefault("base_accuracy", 0.0)
                data.setdefault("entries", [])
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {"base_samples": 0, "base_accuracy": 0.0, "entries": []}


def save_history(history: dict[str, Any]) -> Path:
    hp = get_history_path()
    hp.parent.mkdir(parents=True, exist_ok=True)
    tmp = hp.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    tmp.replace(hp)
    return hp


# ==============================================================================
# Data Processing
# ==============================================================================
def clean_data(df: pd.DataFrame, feature_cols: list[str] | None = None) -> pd.DataFrame:
    """Remove duplicates and >3σ outliers per position group."""
    if df.empty:
        return df.copy()
    feat_cols = feature_cols or select_feature_columns(df)
    df = df.dropna(subset=feat_cols + ["position"])
    df = df.drop_duplicates(subset=feat_cols + ["position"])

    cleaned: list[pd.DataFrame] = []
    for pos in POSITIONS:
        group = df[df["position"] == pos]
        if len(group) < 5:
            if len(group) > 0:
                cleaned.append(group)
            continue
        mask = pd.Series(True, index=group.index)
        for feat in feat_cols:
            mean = group[feat].mean()
            std = group[feat].std()
            if pd.notna(std) and std > 0.001:
                mask &= (group[feat] - mean).abs() <= 3.0 * std
        cleaned.append(group[mask])

    if not cleaned:
        return pd.DataFrame(columns=df.columns)
    return pd.concat(cleaned, ignore_index=True)


def assemble_dataset(
    include_session: str | Path | None = None,
    exclude_sessions: set[str] | None = None,
) -> pd.DataFrame:
    """Assemble dataset from default_dataset.csv + active user sessions with session_id tags."""
    exclude = set(exclude_sessions or set())
    dfs: list[pd.DataFrame] = []

    default_csv = get_default_dataset_path()
    if default_csv.exists():
        try:
            d0 = pd.read_csv(default_csv)
            if "session_id" not in d0.columns:
                d0["session_id"] = "default_base"
            dfs.append(d0)
        except Exception as exc:
            logger.warning("Failed reading default dataset: %s", exc)

    history = load_history()
    sessions_dir = get_sessions_dir()
    for entry in history.get("entries", []):
        if not entry.get("active", True):
            continue
        fname = entry.get("session_file", "")
        if not fname or fname in exclude:
            continue
        fpath = sessions_dir / fname
        if fpath.exists():
            try:
                ds = pd.read_csv(fpath)
                ds["session_id"] = fname
                dfs.append(ds)
            except Exception as exc:
                logger.warning("Failed reading session %s: %s", fname, exc)

    if include_session:
        inc_path = Path(include_session)
        if inc_path.exists():
            try:
                di = pd.read_csv(inc_path)
                di["session_id"] = inc_path.name
                dfs.append(di)
            except Exception as exc:
                logger.warning("Failed reading included session %s: %s", inc_path, exc)

    if not dfs:
        return pd.DataFrame()

    data = pd.concat(dfs, ignore_index=True)
    data = data[data["position"].isin(POSITIONS)]
    data = data.dropna(subset=BASE_FEATURE_NAMES)
    return data.reset_index(drop=True)


# ==============================================================================
# Multi-Model Training
# ==============================================================================
def train_all_models(
    data: pd.DataFrame,
    clean: bool = True,
    test_split: float = 0.20,
    cv_folds: int = 5,
    prefer_head_pose: bool = True,
) -> list[dict[str, Any]]:
    """
    Train all 5 classifiers and return results sorted by holdout accuracy (best first).
    Computes Holdout accuracy, Stratified K-Fold CV, and (when >=2 sessions exist)
    Session-Grouped CV for honest cross-session generalization reporting.
    """
    feat_cols = select_feature_columns(data, prefer_head_pose=prefer_head_pose)
    if clean:
        data = clean_data(data, feature_cols=feat_cols)
    else:
        data = data.dropna(subset=feat_cols + ["position"]).reset_index(drop=True)

    if len(data) < 30:
        return []

    X = data[feat_cols].values
    y = data["position"].values

    class_counts = pd.Series(y).value_counts()
    if len(class_counts) < 2 or int(class_counts.min()) < 2:
        return []

    test_split = max(0.05, min(0.50, float(test_split)))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, stratify=y, random_state=42
    )

    min_train_class = int(pd.Series(y_train).value_counts().min())
    n_splits = max(2, min(int(cv_folds), min_train_class))
    if min_train_class < 2:
        return []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Optional honest cross-session CV if >= 2 distinct sessions exist
    groups = data["session_id"].values if "session_id" in data.columns else None
    unique_groups = np.unique(groups) if groups is not None else np.array([])
    can_group_cv = len(unique_groups) >= 2

    results: list[dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for key in MODEL_ORDER:
            cfg = MODEL_CONFIGS[key]
            try:
                pipeline = cfg["pipeline"]()
                scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
                cv_acc = float(scores.mean())

                pipeline.fit(X_train, y_train)
                holdout_acc = float(pipeline.score(X_test, y_test))

                group_cv_acc: float | None = None
                if can_group_cv and groups is not None:
                    try:
                        n_g = min(5, len(unique_groups))
                        gkf = GroupKFold(n_splits=n_g)
                        g_scores = cross_val_score(
                            cfg["pipeline"](), X, y, cv=gkf, groups=groups, scoring="accuracy"
                        )
                        group_cv_acc = round(float(g_scores.mean()), 4)
                    except Exception:
                        group_cv_acc = None

                pipeline_full = cfg["pipeline"]()
                pipeline_full.fit(X, y)

                results.append({
                    "key": key,
                    "name": cfg["name"],
                    "short": cfg["short"],
                    "cv_accuracy": round(cv_acc, 4),
                    "holdout_accuracy": round(holdout_acc, 4),
                    "group_cv_accuracy": group_cv_acc,
                    "accuracy": round(holdout_acc, 4),
                    "model": pipeline_full,
                    "features": list(feat_cols),
                    "n_samples": len(X),
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                })
            except Exception as exc:
                logger.warning("Training %s failed: %s", cfg["name"], exc)

    results.sort(key=lambda r: r["accuracy"], reverse=True)
    return results


def train_on_data(
    data: pd.DataFrame,
    clean: bool = True,
    model_key: str | None = None,
    cv_folds: int = 5,
    prefer_head_pose: bool = True,
) -> tuple[Any, float, int, str]:
    """
    Train a specific model (or all models if model_key is None).
    Returns (model, accuracy, n_samples, model_name).
    """
    feat_cols = select_feature_columns(data, prefer_head_pose=prefer_head_pose)
    if clean:
        data = clean_data(data, feature_cols=feat_cols)
    else:
        data = data.dropna(subset=feat_cols + ["position"]).reset_index(drop=True)

    if len(data) < 30:
        return None, 0.0, len(data), "N/A"

    X = data[feat_cols].values
    y = data["position"].values

    if model_key and model_key in MODEL_CONFIGS:
        cfg = MODEL_CONFIGS[model_key]
        pipeline = cfg["pipeline"]()
        min_class = int(pd.Series(y).value_counts().min())
        if min_class < 2:
            return None, 0.0, len(X), "N/A"
        n_splits = max(2, min(int(cv_folds), min_class))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
            acc = float(scores.mean())
            pipeline.fit(X, y)
        return pipeline, round(acc, 4), len(X), cfg["name"]

    results = train_all_models(
        data, clean=False, cv_folds=cv_folds, prefer_head_pose=prefer_head_pose
    )
    if not results:
        return None, 0.0, len(X), "N/A"
    best = results[0]
    return best["model"], best["accuracy"], best["n_samples"], best["name"]


# ==============================================================================
# Version-Safe Model I/O
# ==============================================================================
def save_model(
    model: Any,
    accuracy: float,
    n_samples: int,
    model_name: str = "MLP",
    path: Path | None = None,
    all_results: list[dict[str, Any]] | None = None,
    model_key: str | None = None,
    features: list[str] | None = None,
    cv_accuracy: float | None = None,
    group_cv_accuracy: float | None = None,
) -> Path:
    model_dir = get_model_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    target = path or current_model_path()
    payload: dict[str, Any] = {
        "model": model,
        "features": list(features or BASE_FEATURE_NAMES),
        "positions": list(POSITIONS),
        "model_name": model_name,
        "model_key": model_key or "MLP",
        "accuracy": float(accuracy),
        "cv_accuracy": float(cv_accuracy if cv_accuracy is not None else accuracy),
        "group_cv_accuracy": group_cv_accuracy,
        "n_samples": int(n_samples),
        "trained_at": datetime.now().isoformat(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }
    if all_results:
        payload["all_results"] = [
            {
                "key": r["key"],
                "name": r["name"],
                "short": r["short"],
                "accuracy": r["accuracy"],
                "holdout_accuracy": r.get("holdout_accuracy", r["accuracy"]),
                "cv_accuracy": r.get("cv_accuracy", r["accuracy"]),
                "group_cv_accuracy": r.get("group_cv_accuracy"),
                "n_samples": r.get("n_samples", n_samples),
            }
            for r in all_results
        ]
    tmp = target.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(target)
    return target


def save_all_models(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    get_model_dir().mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, Any]] = []
    for r in results:
        p = individual_model_path(r["key"])
        save_model(
            r["model"],
            r["accuracy"],
            r["n_samples"],
            model_name=r["name"],
            path=p,
            all_results=results,
            model_key=r["key"],
            features=r.get("features", BASE_FEATURE_NAMES),
            cv_accuracy=r.get("cv_accuracy"),
            group_cv_accuracy=r.get("group_cv_accuracy"),
        )
        summary.append({
            "key": r["key"],
            "name": r["name"],
            "accuracy": r["accuracy"],
            "path": str(p),
        })
    return summary


def _safe_load_pickle(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with path.open("rb") as f:
                data = pickle.load(f)
        if not isinstance(data, dict) or "model" not in data:
            return None
        # Verify model can actually predict without version mismatch errors
        feats = data.get("features", BASE_FEATURE_NAMES)
        dummy = np.zeros((1, len(feats)), dtype=np.float64)
        _ = data["model"].predict_proba(dummy)
        return data
    except Exception as exc:
        logger.warning("Incompatible or unreadable model %s (%s); will rebuild.", path.name, exc)
        return None


def load_model(path: Path | None = None, auto_rebuild: bool = True) -> dict[str, Any] | None:
    """
    Load model safely. If the pickle was created by an incompatible Python/NumPy/sklearn
    version, automatically rebuild from datasets instead of crashing!
    """
    target = path or current_model_path()
    data = _safe_load_pickle(target)
    if data is not None:
        return data

    if path is None:
        data = _safe_load_pickle(default_model_path())
        if data is not None:
            try:
                shutil.copy2(default_model_path(), current_model_path())
            except OSError:
                pass
            return data

    if auto_rebuild and path is None:
        logger.info("Rebuilding compatible models for current environment...")
        retrained = retrain_current()
        if retrained[0] is not None:
            return _safe_load_pickle(current_model_path())
    return None


def load_individual_model(model_key: str) -> dict[str, Any] | None:
    return _safe_load_pickle(individual_model_path(model_key))


def load_all_results() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for key in MODEL_ORDER:
        data = load_individual_model(key)
        if data:
            cfg = MODEL_CONFIGS.get(key, {})
            results.append({
                "key": key,
                "name": data.get("model_name", cfg.get("name", key)),
                "short": cfg.get("short", key),
                "accuracy": data.get("accuracy", 0.0),
                "holdout_accuracy": data.get("accuracy", 0.0),
                "cv_accuracy": data.get("cv_accuracy", data.get("accuracy", 0.0)),
                "group_cv_accuracy": data.get("group_cv_accuracy"),
                "n_samples": data.get("n_samples", 0),
                "features": data.get("features", BASE_FEATURE_NAMES),
            })
    results.sort(key=lambda r: r["accuracy"], reverse=True)
    return results


# ==============================================================================
# High-Level Operations
# ==============================================================================
def train_default_model(
    model_key: str | None = None,
    test_split: float = 0.20,
    cv_folds: int = 5,
) -> tuple[Any, list[dict[str, Any]]]:
    default_csv = get_default_dataset_path()
    if not default_csv.exists():
        return None, []
    df = pd.read_csv(default_csv)
    results = train_all_models(df, clean=True, test_split=test_split, cv_folds=cv_folds)
    if not results:
        return None, []

    save_all_models(results)
    best = next((r for r in results if r["key"] == model_key), results[0]) if model_key else results[0]
    best_path = individual_model_path(best["key"])
    shutil.copy2(best_path, default_model_path())
    shutil.copy2(best_path, current_model_path())

    history = load_history()
    history["base_samples"] = best["n_samples"]
    history["base_accuracy"] = round(best["accuracy"], 4)
    save_history(history)
    return best["model"], results


def retrain_current(
    model_key: str | None = None,
    test_split: float = 0.20,
    cv_folds: int = 5,
    prefer_head_pose: bool = True,
) -> tuple[Any, float, int, str, list[dict[str, Any]]]:
    data = assemble_dataset()
    if len(data) < 30:
        return None, 0.0, 0, "N/A", []

    results = train_all_models(
        data,
        clean=True,
        test_split=test_split,
        cv_folds=cv_folds,
        prefer_head_pose=prefer_head_pose,
    )
    if not results:
        return None, 0.0, 0, "N/A", []

    save_all_models(results)
    best = next((r for r in results if r["key"] == model_key), results[0]) if model_key else results[0]
    best_path = individual_model_path(best["key"])
    shutil.copy2(best_path, current_model_path())
    if not default_model_path().exists():
        shutil.copy2(best_path, default_model_path())

    return best["model"], best["accuracy"], best["n_samples"], best["name"], results


def switch_model(model_key: str) -> dict[str, Any] | None:
    src = individual_model_path(model_key)
    if _safe_load_pickle(src) is None:
        # Rebuild individual models if missing or version-mismatched
        retrain_current(model_key=model_key)
        return _safe_load_pickle(current_model_path())
    shutil.copy2(src, current_model_path())
    return _safe_load_pickle(current_model_path())
