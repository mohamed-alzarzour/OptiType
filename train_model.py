"""
Model Trainer — OptiType
=================================================
Multi-algorithm training: SVM, Random Forest, KNN, Gradient Boosting, MLP.
Automatically selects the best model, with user override support.
"""

import os
import glob
import json
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split

from features import FEATURE_NAMES, POSITIONS
from paths import USER_DATA_DIR

DATA_DIR = os.path.join(USER_DATA_DIR, 'data')
MODEL_DIR = os.path.join(USER_DATA_DIR, 'models')
DEFAULT_DATA = os.path.join(DATA_DIR, 'default_dataset.csv')
USER_DIR = os.path.join(DATA_DIR, 'user_sessions')
HISTORY_FILE = os.path.join(MODEL_DIR, 'history.json')
CURRENT_MODEL = os.path.join(MODEL_DIR, 'current_model.pkl')
DEFAULT_MODEL = os.path.join(MODEL_DIR, 'default_model.pkl')


# ==============================================================================
# Model Definitions — all support predict_proba()
# ==============================================================================
MODEL_CONFIGS = {
    'SVM': {
        'name': 'SVM (RBF)',
        'short': 'SVM',
        'pipeline': lambda: Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(kernel='rbf', C=10, gamma='scale',
                        probability=True, random_state=42))
        ]),
    },
    'RandomForest': {
        'name': 'Random Forest',
        'short': 'RF',
        'pipeline': lambda: Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(
                n_estimators=100, max_depth=None, min_samples_split=3,
                random_state=42, n_jobs=-1))
        ]),
    },
    'KNN': {
        'name': 'K-Nearest Neighbors',
        'short': 'KNN',
        'pipeline': lambda: Pipeline([
            ('scaler', StandardScaler()),
            ('clf', KNeighborsClassifier(n_neighbors=7, weights='distance', n_jobs=-1))
        ]),
    },
    'GradientBoosting': {
        'name': 'Gradient Boosting',
        'short': 'GB',
        'pipeline': lambda: Pipeline([
            ('scaler', StandardScaler()),
            ('clf', GradientBoostingClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                random_state=42))
        ]),
    },
    'MLP': {
        'name': 'Neural Network (MLP)',
        'short': 'MLP',
        'pipeline': lambda: Pipeline([
            ('scaler', StandardScaler()),
            ('clf', MLPClassifier(
                hidden_layer_sizes=(64, 32), activation='relu',
                max_iter=500, random_state=42))
        ]),
    },
}

MODEL_ORDER = ['SVM', 'RandomForest', 'KNN', 'GradientBoosting', 'MLP']


# ==============================================================================
# History
# ==============================================================================
def load_history():
    """Load training history."""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return {"base_samples": 0, "base_accuracy": 0, "entries": []}


def save_history(history):
    """Save training history."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)


# ==============================================================================
# Data Processing
# ==============================================================================
def clean_data(df):
    """Remove outliers (>3σ per position group) and duplicates."""
    df = df.drop_duplicates(subset=FEATURE_NAMES + ['position'])
    cleaned = []
    for pos in POSITIONS:
        group = df[df['position'] == pos]
        if len(group) < 5:
            cleaned.append(group)
            continue
        mask = pd.Series(True, index=group.index)
        for feat in FEATURE_NAMES:
            mean = group[feat].mean()
            std = group[feat].std()
            if std > 0.001:
                mask &= (group[feat] - mean).abs() <= 3 * std
        cleaned.append(group[mask])
    return pd.concat(cleaned, ignore_index=True)


def assemble_dataset(include_session=None, exclude_sessions=None):
    """
    Assemble training dataset from default + active user sessions.

    Args:
        include_session: path to a new session file to include (even if not in history)
        exclude_sessions: set of session filenames to skip
    """
    exclude = set(exclude_sessions or [])

    # Load default
    dfs = []
    if os.path.exists(DEFAULT_DATA):
        dfs.append(pd.read_csv(DEFAULT_DATA))

    # Load active user sessions
    history = load_history()
    for entry in history.get('entries', []):
        if not entry.get('active', True):
            continue
        fname = entry['session_file']
        if fname in exclude:
            continue
        fpath = os.path.join(USER_DIR, fname)
        if os.path.exists(fpath):
            dfs.append(pd.read_csv(fpath))

    # Include new session if provided
    if include_session and os.path.exists(include_session):
        dfs.append(pd.read_csv(include_session))

    if not dfs:
        return pd.DataFrame()

    data = pd.concat(dfs, ignore_index=True)
    data = data[data['position'].isin(POSITIONS)]
    data = data.dropna(subset=FEATURE_NAMES)
    return data


# ==============================================================================
# Multi-Model Training
# ==============================================================================
def train_all_models(data, clean=True, test_split=0.20):
    """
    Train ALL models on the data and return comparison results.

    Uses cross-validation for model comparison, and a holdout test set
    for realistic accuracy estimation.

    Returns list of dicts, sorted by accuracy (best first):
    [
        {
            'key': 'SVM',
            'name': 'SVM (RBF)',
            'short': 'SVM',
            'cv_accuracy': 0.97,
            'holdout_accuracy': 0.92,
            'accuracy': 0.92,         # holdout used as primary
            'model': <fitted pipeline>,
            'n_samples': 1500,
        },
        ...
    ]
    """
    if clean:
        data = clean_data(data)

    X = data[FEATURE_NAMES].values
    y = data['position'].values

    if len(X) < 30:
        return []

    # Split holdout test set
    test_split = max(0.05, min(0.50, test_split))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, stratify=y, random_state=42
    )

    min_class = min(pd.Series(y_train).value_counts())
    n_splits = min(5, min_class) if min_class >= 2 else 2
    if n_splits < 2:
        return []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = []

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for key in MODEL_ORDER:
            cfg = MODEL_CONFIGS[key]
            try:
                pipeline = cfg['pipeline']()

                # CV accuracy (on training set)
                scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy')
                cv_acc = float(scores.mean())

                # Train on full training set, evaluate on holdout
                pipeline.fit(X_train, y_train)
                holdout_acc = float(pipeline.score(X_test, y_test))

                # Refit on ALL data for deployment
                pipeline_full = cfg['pipeline']()
                pipeline_full.fit(X, y)

                results.append({
                    'key': key,
                    'name': cfg['name'],
                    'short': cfg['short'],
                    'cv_accuracy': round(cv_acc, 4),
                    'holdout_accuracy': round(holdout_acc, 4),
                    'accuracy': round(holdout_acc, 4),  # primary metric
                    'model': pipeline_full,
                    'n_samples': len(X),
                    'n_train': len(X_train),
                    'n_test': len(X_test),
                })
            except Exception as e:
                print(f"  Warning: {cfg['name']} failed: {e}")

    # Sort by holdout accuracy, best first
    results.sort(key=lambda r: r['accuracy'], reverse=True)
    return results


def train_on_data(data, clean=True, model_key=None):
    """
    Train a specific model (or the best) on assembled data.
    Returns (model, accuracy, n_samples, model_name).

    If model_key is None, trains all and picks the best.
    If model_key is specified, trains only that model.
    """
    if clean:
        data = clean_data(data)

    X = data[FEATURE_NAMES].values
    y = data['position'].values

    if len(X) < 30:
        return None, 0, len(X), 'N/A'

    if model_key and model_key in MODEL_CONFIGS:
        # Train specific model
        cfg = MODEL_CONFIGS[model_key]
        pipeline = cfg['pipeline']()

        min_class = min(pd.Series(y).value_counts())
        n_splits = min(5, min_class) if min_class >= 2 else 2
        if n_splits < 2:
            return None, 0, len(X), 'N/A'

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
            accuracy = float(scores.mean())
            pipeline.fit(X, y)

        return pipeline, accuracy, len(X), cfg['name']
    else:
        # Train all, pick best
        results = train_all_models(data, clean=False)
        if not results:
            return None, 0, len(X), 'N/A'
        best = results[0]
        return best['model'], best['accuracy'], best['n_samples'], best['name']


# ==============================================================================
# Model I/O
# ==============================================================================
def _model_path(model_key):
    """Get the path for an individual model file."""
    return os.path.join(MODEL_DIR, f'model_{model_key}.pkl')


def save_model(model, accuracy, n_samples, model_name='SVM', path=None,
               all_results=None, model_key=None):
    """Save model to pickle."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = path or CURRENT_MODEL
    data = {
        'model': model,
        'features': FEATURE_NAMES,
        'positions': POSITIONS,
        'model_name': model_name,
        'model_key': model_key or 'SVM',
        'accuracy': accuracy,
        'n_samples': n_samples,
        'trained_at': datetime.now().isoformat(),
    }
    if all_results:
        data['all_results'] = [
            {'key': r['key'], 'name': r['name'], 'short': r['short'],
             'accuracy': r['accuracy']}
            for r in all_results
        ]
    with open(path, 'wb') as f:
        pickle.dump(data, f)
    return path


def save_all_models(results):
    """Save each trained model to its own file (model_SVM.pkl, etc.)."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    summary = []
    for r in results:
        path = _model_path(r['key'])
        save_model(r['model'], r['accuracy'], r['n_samples'],
                   model_name=r['name'], path=path,
                   all_results=results, model_key=r['key'])
        summary.append({'key': r['key'], 'name': r['name'],
                        'accuracy': r['accuracy'], 'path': path})
    return summary


def load_model(path=None):
    """Load model from pickle. Returns dict or None."""
    path = path or CURRENT_MODEL
    if not os.path.exists(path):
        path = DEFAULT_MODEL
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_individual_model(model_key):
    """Load a specific model by key. Returns dict or None."""
    path = _model_path(model_key)
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_all_results():
    """Load all saved model summaries. Returns list of result dicts sorted by accuracy."""
    results = []
    for key in MODEL_ORDER:
        data = load_individual_model(key)
        if data:
            cfg = MODEL_CONFIGS.get(key, {})
            results.append({
                'key': key,
                'name': data.get('model_name', cfg.get('name', key)),
                'short': cfg.get('short', key),
                'accuracy': data.get('accuracy', 0),
                'holdout_accuracy': data.get('accuracy', 0),
                'cv_accuracy': data.get('accuracy', 0),
                'n_samples': data.get('n_samples', 0),
                'n_train': 0,
                'n_test': 0,
            })
    results.sort(key=lambda r: r['accuracy'], reverse=True)
    return results


# ==============================================================================
# High-Level Training Functions
# ==============================================================================
def train_default_model(model_key=None):
    """Train and save the default model from default_dataset.csv."""
    import shutil
    if not os.path.exists(DEFAULT_DATA):
        print("  ✗ No default dataset found")
        return None, []
    df = pd.read_csv(DEFAULT_DATA)

    results = train_all_models(df)
    if not results:
        return None, []

    # Save ALL models individually
    save_all_models(results)

    # Pick best (or user-specified)
    if model_key:
        best = next((r for r in results if r['key'] == model_key), results[0])
    else:
        best = results[0]

    # Set best as current + default
    best_path = _model_path(best['key'])
    shutil.copy2(best_path, DEFAULT_MODEL)
    shutil.copy2(best_path, CURRENT_MODEL)

    history = load_history()
    history['base_samples'] = best['n_samples']
    history['base_accuracy'] = round(best['accuracy'], 4)
    save_history(history)
    print(f"  ✓ Default model: {best['name']} — {best['accuracy']:.1%} ({best['n_samples']} samples)")
    return best['model'], results


def retrain_current(model_key=None):
    """
    Retrain ALL models from default + all active sessions.
    Saves each model separately. Sets the best (or specified) as current.
    Returns (model, accuracy, n_samples, model_name, all_results).
    """
    import shutil
    data = assemble_dataset()
    if len(data) < 30:
        return None, 0, 0, 'N/A', []

    results = train_all_models(data)
    if not results:
        return None, 0, 0, 'N/A', []

    # Save ALL models individually
    save_all_models(results)

    # Pick best (or user-specified)
    if model_key:
        best = next((r for r in results if r['key'] == model_key), results[0])
    else:
        best = results[0]

    # Set best as current
    best_path = _model_path(best['key'])
    shutil.copy2(best_path, CURRENT_MODEL)

    return best['model'], best['accuracy'], best['n_samples'], best['name'], results


def switch_model(model_key):
    """
    Switch to a different pre-trained model — NO retraining.
    Just copies the saved model_<key>.pkl to current_model.pkl.
    Returns (model_data_dict) or None if model file doesn't exist.
    """
    import shutil
    src = _model_path(model_key)
    if not os.path.exists(src):
        return None
    shutil.copy2(src, CURRENT_MODEL)
    md = load_model(CURRENT_MODEL)
    return md
