"""
trainer.py
----------
Trains and evaluates multiple ML classifiers for intrusion detection.
Saves the best model + scaler to disk for use by the IDS engine.

Usage:
    python trainer.py [--samples N] [--output-dir DIR]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Ensure src/ is importable regardless of working directory
sys.path.insert(0, str(Path(__file__).parent))
from data_generator import generate_dataset, get_feature_columns

# ─── Constants ────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20

CLASSIFIERS = {
    "RandomForest": RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        min_samples_split=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "DecisionTree": DecisionTreeClassifier(
        max_depth=15,
        min_samples_split=10,
        random_state=RANDOM_STATE,
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=RANDOM_STATE,
    ),
    "LogisticRegression": LogisticRegression(
        max_iter=500,
        C=1.0,
        random_state=RANDOM_STATE,
    ),
}

# ─── Helpers ──────────────────────────────────────────────────────────────────

def _banner(msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def _prepare_data(n_samples: int):
    """Generate dataset and return X_train, X_test, y_train, y_test + metadata."""
    print(f"[*] Generating {n_samples:,} synthetic traffic records …")
    df      = generate_dataset(n_samples)
    features = get_feature_columns()

    X = df[features].values
    y_raw = df["label"].values

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler, le, features


def _train_and_evaluate(name: str, clf, X_train, X_test, y_train, y_test, le) -> dict:
    """Train one classifier, return evaluation metrics."""
    print(f"\n[*] Training {name} …", end="", flush=True)
    t0 = time.time()
    clf.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f" done ({elapsed:.1f}s)")

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average="weighted")

    print(f"    Accuracy : {acc:.4f}")
    print(f"    F1-score : {f1:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=le.classes_))

    return {
        "name":          name,
        "accuracy":      round(acc, 4),
        "f1_weighted":   round(f1, 4),
        "train_time_s":  round(elapsed, 2),
        "classifier":    clf,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def train(n_samples: int = 20_000, output_dir: str = "models") -> dict:
    _banner("IDS Machine Learning Trainer")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, scaler, le, features = _prepare_data(n_samples)

    results = []
    for name, clf in CLASSIFIERS.items():
        res = _train_and_evaluate(name, clf, X_train, X_test, y_train, y_test, le)
        results.append(res)

    # Pick best model by F1
    best = max(results, key=lambda r: r["f1_weighted"])
    _banner(f"Best model: {best['name']}  (F1={best['f1_weighted']})")

    # Save artifacts
    joblib.dump(best["classifier"], output_path / "ids_model.pkl")
    joblib.dump(scaler,              output_path / "scaler.pkl")
    joblib.dump(le,                  output_path / "label_encoder.pkl")
    joblib.dump(features,            output_path / "features.pkl")

    # Save metrics summary
    summary = {
        "best_model":  best["name"],
        "best_f1":     best["f1_weighted"],
        "best_acc":    best["accuracy"],
        "all_results": [
            {k: v for k, v in r.items() if k != "classifier"}
            for r in results
        ],
    }
    with open(output_path / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[+] Artifacts saved to: {output_path.resolve()}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IDS ML models")
    parser.add_argument("--samples",    type=int, default=20_000)
    parser.add_argument("--output-dir", type=str, default="../models")
    args = parser.parse_args()

    train(n_samples=args.samples, output_dir=args.output_dir)
