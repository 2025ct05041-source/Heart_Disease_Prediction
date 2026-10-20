#!/usr/bin/env python3
"""
Train and evaluate classification models for the UCI Heart Disease dataset.

Models
  - Logistic Regression: linear baseline, interpretable coefficients.
  - Random Forest: non-linear ensemble, captures feature interactions.

Process
  1. Load the prepared features (prepare_features.py output).
  2. 5-fold stratified cross-validation on the training set to compare models.
  3. Fit each model on the full training set.
  4. Evaluate once on the held-out test set.
  5. Save the models, metrics, and figures.

Inputs
  data/heart_disease/final/X_train.csv, X_test.csv, y_train.csv, y_test.csv

Outputs
  models/logistic_regression.joblib, models/random_forest.joblib
  reports/model_metrics.csv
  reports/figures/07_roc_curves.png, 08_confusion_matrices.png,
  09_random_forest_feature_importance.png

Requires: pandas, numpy, matplotlib, scikit-learn, joblib
"""

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data/heart_disease/final")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")
FIG_DIR = REPORT_DIR / "figures"

RANDOM_STATE = 42
CV_FOLDS = 5


def load_data():
    files = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    missing = [f for f in files if not (DATA_DIR / f).exists()]
    if missing:
        sys.exit(f"Missing {missing} in {DATA_DIR.resolve()}\n"
                 "Run prepare_features.py first.")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv")["disease"].to_numpy()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv")["disease"].to_numpy()
    return X_train, X_test, y_train, y_test


def build_models():
    # Logistic Regression is sensitive to feature scale, so the pipeline
    # standardises features inside each CV fold. Random Forest does not need
    # scaling, since its splits depend only on the feature ordering.
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced",
                               random_state=RANDOM_STATE)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }


def cross_validate_models(models, X, y):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = []
    for name, model in models.items():
        res = cross_validate(model, X, y, cv=cv, scoring=scoring)
        rows.append({
            "model": name,
            **{f"cv_{m}_mean": res[f"test_{m}"].mean() for m in scoring},
            **{f"cv_{m}_std": res[f"test_{m}"].std() for m in scoring},
        })
    return pd.DataFrame(rows).set_index("model")


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }, y_pred, y_prob


def plot_roc_curves(fitted, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    ax.set(title="ROC curves on the test set")
    ax.legend(loc="lower right")
    save(fig, FIG_DIR / "07_roc_curves.png")


def plot_confusion_matrices(fitted, X_test, y_test):
    fig, axes = plt.subplots(1, len(fitted), figsize=(6 * len(fitted), 5))
    for ax, (name, model) in zip(np.atleast_1d(axes), fitted.items()):
        ConfusionMatrixDisplay.from_estimator(
            model, X_test, y_test, display_labels=["No disease", "Disease"],
            cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(name)
    fig.suptitle("Confusion matrices (test set)", fontweight="bold")
    fig.tight_layout()
    save(fig, FIG_DIR / "08_confusion_matrices.png")


def plot_rf_importance(rf, feature_names):
    importances = pd.Series(rf.feature_importances_, index=feature_names)
    importances = importances.sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(importances.index, importances.values, color="#4C72B0")
    ax.set(title="Random Forest feature importance",
           xlabel="Mean decrease in impurity")
    save(fig, FIG_DIR / "09_random_forest_feature_importance.png")


def save(fig, path: Path):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main() -> None:
    X_train, X_test, y_train, y_test = load_data()
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"Disease rate  train: {y_train.mean():.1%}  test: {y_test.mean():.1%}")

    models = build_models()

    # 1. Cross-validation on the training set only, to compare models
    print(f"\n=== {CV_FOLDS}-fold stratified cross-validation (training set) ===")
    cv_df = cross_validate_models(models, X_train, y_train)
    print(cv_df.round(3).T.to_string())

    # 2. Fit on the full training set and evaluate on the held-out test set
    print("\n=== Held-out test set ===")
    fitted, test_rows = {}, []
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        metrics, _, _ = evaluate(model, X_test, y_test)
        test_rows.append({"model": name,
                          **{f"test_{k}": v for k, v in metrics.items()}})
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib")

    test_df = pd.DataFrame(test_rows).set_index("model")
    print(test_df.round(3).T.to_string())

    # 3. Save metrics and figures
    REPORT_DIR.mkdir(exist_ok=True)
    metrics_df = cv_df.join(test_df)
    metrics_df.to_csv(REPORT_DIR / "model_metrics.csv")
    print(f"\nSaved {REPORT_DIR / 'model_metrics.csv'}")

    plot_roc_curves(fitted, X_test, y_test)
    plot_confusion_matrices(fitted, X_test, y_test)
    plot_rf_importance(fitted["Random Forest"], X_train.columns)

    # 4. Report the best model by cross-validated ROC-AUC
    best = cv_df["cv_roc_auc_mean"].idxmax()
    print(f"\nBest model by CV ROC-AUC: {best} "
          f"({cv_df.loc[best, 'cv_roc_auc_mean']:.3f})")
    print("Done.")


if __name__ == "__main__":
    main()
