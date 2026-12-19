"""
Multi-User Dataset & Default Model Store — OptiType v8.0
========================================================
Replaces the duplicated file/user registry logic in default_model_creator/creator.py.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from optitype.core.features import ALL_FEATURE_NAMES, BASE_FEATURE_NAMES, POSITIONS
from optitype.ml import evaluator, trainer
from optitype.paths import (
    get_creator_data_dir,
    get_creator_users_path,
    get_default_dataset_path,
)


def safe_username(name: str) -> str:
    """Convert any display name into a non-empty filesystem-safe directory slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "participant"


def user_dir(name: str) -> Path:
    return get_creator_data_dir() / safe_username(name)


def load_users() -> dict[str, Any]:
    up = get_creator_users_path()
    if up.exists():
        try:
            with up.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("users"), list):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {"users": []}


def save_users(data: dict[str, Any]) -> Path:
    up = get_creator_users_path()
    up.parent.mkdir(parents=True, exist_ok=True)
    tmp = up.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(up)
    return up


def add_session_record(
    participant_name: str,
    session_file: str,
    report: dict[str, Any],
    accepted: bool,
) -> dict[str, Any]:
    """Attach a newly collected session to an existing or new participant (deduped by slug)."""
    users_data = load_users()
    users: list[dict[str, Any]] = users_data["users"]
    target_slug = safe_username(participant_name)

    entry = {
        "file": session_file,
        "samples": int(report.get("samples", 0)),
        "per_position": report.get("per_position", {}),
        "consistency": float(report.get("quality_score", report.get("consistency", 0.0))),
        "outlier_pct": float(report.get("outlier_pct", 0.0)),
        "outlier_count": int(report.get("outlier_count", 0)),
        "collected_at": datetime.now().isoformat(),
        "accepted": bool(accepted),
    }

    existing = next((u for u in users if safe_username(u.get("name", "")) == target_slug), None)
    if existing is not None:
        existing.setdefault("sessions", []).append(entry)
        existing["accepted"] = any(s.get("accepted", False) for s in existing["sessions"])
    else:
        users.append({
            "name": participant_name.strip(),
            "sessions": [entry],
            "accepted": bool(accepted),
        })

    save_users(users_data)
    return users_data


def toggle_session_accepted(user_index: int, session_index: int) -> dict[str, Any]:
    users_data = load_users()
    u = users_data["users"][user_index]
    s = u["sessions"][session_index]
    s["accepted"] = not s.get("accepted", False)
    u["accepted"] = any(x.get("accepted", False) for x in u["sessions"])
    save_users(users_data)
    return users_data


def delete_session(user_index: int, session_index: int) -> dict[str, Any]:
    users_data = load_users()
    u = users_data["users"][user_index]
    s = u["sessions"].pop(session_index)
    fpath = user_dir(u["name"]) / s.get("file", "")
    if fpath.exists():
        fpath.unlink()
    u["accepted"] = any(x.get("accepted", False) for x in u["sessions"])
    if not u["sessions"]:
        ud = user_dir(u["name"])
        if ud.is_dir():
            shutil.rmtree(ud, ignore_errors=True)
        users_data["users"].pop(user_index)
    save_users(users_data)
    return users_data


def delete_user(user_index: int) -> dict[str, Any]:
    users_data = load_users()
    u = users_data["users"].pop(user_index)
    ud = user_dir(u["name"])
    if ud.is_dir():
        shutil.rmtree(ud, ignore_errors=True)
    save_users(users_data)
    return users_data


def reevaluate_session(user_index: int, session_index: int) -> dict[str, Any] | None:
    users_data = load_users()
    u = users_data["users"][user_index]
    s = u["sessions"][session_index]
    fpath = user_dir(u["name"]) / s.get("file", "")
    if not fpath.exists():
        return None
    report = evaluator.evaluate_session(fpath, compute_impact=False)
    s["samples"] = report["samples"]
    s["per_position"] = report["per_position"]
    s["consistency"] = report["quality_score"]
    s["outlier_pct"] = report["outlier_pct"]
    s["outlier_count"] = report["outlier_count"]
    s["accepted"] = report["recommendation"] == "KEEP"
    u["accepted"] = any(x.get("accepted", False) for x in u["sessions"])
    save_users(users_data)
    return report


def build_default_dataset_and_models(
    test_split: float = 0.20,
    cv_folds: int = 5,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Merge all accepted sessions, write data/default_dataset.csv, and train all 5 models."""
    users_data = load_users()
    dfs: list[pd.DataFrame] = []
    for u in users_data.get("users", []):
        ud = user_dir(u.get("name", ""))
        for s in u.get("sessions", []):
            if not s.get("accepted", False):
                continue
            fp = ud / s.get("file", "")
            if fp.exists():
                df = pd.read_csv(fp)
                df["session_id"] = f"{safe_username(u['name'])}_{s['file']}"
                dfs.append(df)

    if not dfs:
        return pd.DataFrame(), []

    merged = pd.concat(dfs, ignore_index=True)
    merged = merged[merged["position"].isin(POSITIONS)]
    feat_cols = trainer.select_feature_columns(merged)
    cleaned = trainer.clean_data(merged, feature_cols=feat_cols)

    results = trainer.train_all_models(
        cleaned, clean=False, test_split=test_split, cv_folds=cv_folds
    )
    if not results:
        return cleaned, []

    # Save anonymized default_dataset.csv (no participant names)
    out_csv = get_default_dataset_path()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    save_cols = ["position", "timestamp"] + [c for c in ALL_FEATURE_NAMES if c in cleaned.columns]
    if not any(c in save_cols for c in BASE_FEATURE_NAMES):
        save_cols = ["position", "timestamp"] + BASE_FEATURE_NAMES
    cleaned[save_cols].to_csv(out_csv, index=False)

    trainer.save_all_models(results)
    best = results[0]
    best_path = trainer.individual_model_path(best["key"])
    shutil.copy2(best_path, trainer.default_model_path())
    shutil.copy2(best_path, trainer.current_model_path())

    history = trainer.load_history()
    history["base_samples"] = best["n_samples"]
    history["base_accuracy"] = round(best["accuracy"], 4)
    trainer.save_history(history)

    return cleaned, results
