#!/usr/bin/env python3
"""
Hyperparameter tuning and model selection for the UCI Heart Disease dataset.

Method
  1. Nested cross-validation gives an almost unbiased estimate of each model's
     performance with tuning included.
       - Outer 5-fold stratified CV estimates generalisation.
       - Inner 5-fold stratified CV (GridSearchCV) picks hyperparameters
         inside each outer training fold.
  2. Grid search on the full training set produces the final tuned model.
  3. The tuned models are evaluated once on the held-out test set, alongside
     the untuned baselines from train_models.py.
  4. The model with the highest nested-CV ROC-AUC is selected.
  5. A Markdown report documenting the whole process is written to
     reports/model_selection_report.md.

Inputs
  data/heart_disease/final/X_train.csv, X_test.csv, y_train.csv, y_test.csv
  models/logistic_regression.joblib, random_forest.joblib (optional baselines)

Outputs
  models/tuned_logistic_regression.joblib, tuned_random_forest.joblib
  models/selected_model.joblib
  reports/tuning_logistic_regression.csv, tuning_random_forest.csv
  reports/nested_cv_results.csv, test_results.csv
  reports/model_selection_report.md

Runtime: a few minutes, mostly the nested Random Forest search.
Requires: pandas, numpy, scikit-learn, joblib
"""

import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data/heart_disease/final")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

RANDOM_STATE = 42
OUTER_FOLDS = 5
INNER_FOLDS = 5

# Scoring used everywhere. ROC-AUC is the primary metric for tuning and
# selection because it is threshold-independent and measures how well the
# model ranks patients by risk. The other metrics are reported for context.
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
PRIMARY = "roc_auc"
LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
          "f1": "F1", "roc_auc": "ROC-AUC"}


# ----------------------------------------------------------------------------
# Data and model definitions
# ----------------------------------------------------------------------------
def load_data():
    needed = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    missing = [f for f in needed if not (DATA_DIR / f).exists()]
    if missing:
        sys.exit(f"Missing {missing} in {DATA_DIR.resolve()}\n"
                 "Run prepare_features.py first.")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv")["disease"].to_numpy()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv")["disease"].to_numpy()
    return X_train, X_test, y_train, y_test


def search_spaces():
    """Each entry: (estimator, hyperparameter grid).

    Logistic Regression sits in a pipeline so the scaler is refitted inside
    every CV fold, which avoids leakage. Random Forest needs no scaling.
    n_jobs=1 for the forest, because GridSearchCV already parallelises.
    """
    return {
        "Logistic Regression": (
            make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000,
                                             class_weight="balanced",
                                             random_state=RANDOM_STATE)),
            {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced",
                                   random_state=RANDOM_STATE, n_jobs=1),
            {
                "n_estimators": [200, 500],
                "max_depth": [None, 4, 8],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2"],
            },
        ),
    }


def make_search(estimator, grid):
    inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
    return GridSearchCV(estimator, grid, scoring=SCORING, refit=PRIMARY,
                        cv=inner_cv, n_jobs=-1)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def nested_cv(estimator, grid, X, y):
    """Outer CV over the whole tuning procedure. Returns per-fold scores and
    the hyperparameters chosen in each outer fold."""
    outer_cv = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
    res = cross_validate(make_search(estimator, grid), X, y, cv=outer_cv,
                         scoring=SCORING, return_estimator=True, n_jobs=1)
    scores = {m: res[f"test_{m}"] for m in SCORING}
    chosen = [est.best_params_ for est in res["estimator"]]
    return scores, chosen


def tune_on_full_train(estimator, grid, X, y):
    search = make_search(estimator, grid)
    search.fit(X, y)
    return search


def test_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


# ----------------------------------------------------------------------------
# Report helpers
# ----------------------------------------------------------------------------
def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def slug(name):
    return name.lower().replace(" ", "_")


def mean_sd(values):
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    X_train, X_test, y_train, y_test = load_data()
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    spaces = search_spaces()
    n_candidates = {name: int(np.prod([len(v) for v in grid.values()]))
                    for name, (_, grid) in spaces.items()}

    nested_scores, chosen_params, tuned, tuning_tables = {}, {}, {}, {}

    for name, (estimator, grid) in spaces.items():
        print(f"\n=== {name}: {n_candidates[name]} candidate configurations ===")

        print(f"Nested CV ({OUTER_FOLDS} outer x {INNER_FOLDS} inner)...")
        nested_scores[name], chosen_params[name] = nested_cv(
            estimator, grid, X_train, y_train)
        print(f"  ROC-AUC {mean_sd(nested_scores[name]['roc_auc'])}")

        print("Grid search on full training set...")
        search = tune_on_full_train(estimator, grid, X_train, y_train)
        tuned[name] = search
        tuning_tables[name] = pd.DataFrame(search.cv_results_)
        tuning_tables[name].to_csv(REPORT_DIR / f"tuning_{slug(name)}.csv",
                                   index=False)
        joblib.dump(search.best_estimator_,
                    MODEL_DIR / f"tuned_{slug(name)}.joblib")
        print(f"  Best params: {search.best_params_}")
        print(f"  Best inner CV ROC-AUC: {search.best_score_:.3f}")

    # Model selection: highest mean nested-CV ROC-AUC
    mean_auc = {n: np.mean(nested_scores[n]["roc_auc"]) for n in spaces}
    selected = max(mean_auc, key=mean_auc.get)
    runner_up = sorted(mean_auc, key=mean_auc.get)[0]
    auc_gap = mean_auc[selected] - mean_auc[runner_up]
    joblib.dump(tuned[selected].best_estimator_, MODEL_DIR / "selected_model.joblib")

    # Held-out test evaluation: tuned models plus untuned baselines
    test_rows = []
    for name in spaces:
        test_rows.append((f"{name} (tuned)",
                          test_metrics(tuned[name].best_estimator_, X_test, y_test)))
    for name in spaces:
        baseline_path = MODEL_DIR / f"{slug(name)}.joblib"
        if baseline_path.exists():
            test_rows.append((f"{name} (default)",
                              test_metrics(joblib.load(baseline_path), X_test, y_test)))

    # Save tables
    nested_df = pd.DataFrame(
        {name: {m: np.mean(v) for m, v in nested_scores[name].items()}
         for name in spaces}).T
    nested_df.to_csv(REPORT_DIR / "nested_cv_results.csv")
    test_df = pd.DataFrame({label: m for label, m in test_rows}).T
    test_df.to_csv(REPORT_DIR / "test_results.csv")

    # ------------------------------------------------------------------
    # Markdown report
    # ------------------------------------------------------------------
    metric_keys = list(SCORING)
    nested_table = md_table(
        ["Model"] + [LABELS[m] for m in metric_keys],
        [[name] + [mean_sd(nested_scores[name][m]) for m in metric_keys]
         for name in spaces])

    param_rows = []
    for name in spaces:
        for i, params in enumerate(chosen_params[name], start=1):
            param_rows.append([name, f"Fold {i}", str(params)])
    param_table = md_table(["Model", "Outer fold", "Selected hyperparameters"],
                           param_rows)

    final_rows = [[name, f"{tuned[name].best_params_}",
                   f"{tuned[name].best_score_:.3f}"] for name in spaces]
    final_table = md_table(["Model", "Best hyperparameters",
                            "Inner CV ROC-AUC"], final_rows)

    test_table = md_table(
        ["Model"] + [LABELS[m] for m in metric_keys] + ["TN", "FP", "FN", "TP"],
        [[label] + [f"{m[k]:.3f}" for k in metric_keys] +
         [m["TN"], m["FP"], m["FN"], m["TP"]]
         for label, m in test_rows])

    if auc_gap < 0.01:
        gap_text = ("The gap is under 0.01 ROC-AUC, which is within the fold-to-fold "
                    "variation. Both models are effectively equivalent on this data. "
                    "Choose the one that is easier to explain or deploy.")
    else:
        gap_text = (f"The gap of {auc_gap:.3f} ROC-AUC is larger than the fold-to-fold "
                    "variation, so the choice is supported by the data.")

    report = f"""# Model Selection and Tuning Report

Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} by `tune_and_select_models.py`.

## 1. Objective

Predict the presence of heart disease (binary: 0 = no disease, 1 = disease) from
clinical features in the UCI Heart Disease (Cleveland) dataset. The purpose is to
select and tune a classifier and to estimate how well it generalises.

## 2. Data and preparation

- Training set: {X_train.shape[0]} rows, {X_train.shape[1]} features. Test set: {X_test.shape[0]} rows.
- Cleaning, encoding, and scaling are described in `preprocess_and_eda.py` and `prepare_features.py`.
- The train/test split was stratified (80/20, seed {RANDOM_STATE}), so both sets have the same disease rate ({y_train.mean():.1%}).
- The encoder and scaler were fitted on the training set only.

## 3. Evaluation design

The method uses nested cross-validation to avoid optimistic bias:

- **Outer loop:** {OUTER_FOLDS}-fold stratified CV estimates generalisation. Each outer fold is held out in turn.
- **Inner loop:** {INNER_FOLDS}-fold stratified CV, run by `GridSearchCV`, selects hyperparameters using only the outer training data.
- **Final model:** the grid search is rerun on the full training set. The resulting model is evaluated once on the held-out test set.

The test set is not used for any choice in this report. The test scores are a final check, not a basis for selection.

## 4. Metrics

| Metric | Definition | Why it matters here |
|---|---|---|
| Accuracy | Share of correct predictions | Easy to read, but misleading if classes are unbalanced. |
| Precision | Of patients flagged as diseased, the share who truly have it | Measures false alarms and the cost of unnecessary follow-up. |
| Recall (sensitivity) | Of patients who truly have disease, the share flagged | Measures missed cases, usually the most costly error in screening. |
| F1 | Harmonic mean of precision and recall | Balances the two when both matter. |
| ROC-AUC | Probability that a random diseased patient receives a higher risk score than a random healthy one | Threshold-independent ranking quality. **Primary metric for tuning and selection.** |

All classifiers use `class_weight="balanced"`, so the minority class is not ignored during training.
Predictions use the default 0.5 threshold. Precision and recall shift when the threshold changes, but ROC-AUC does not.

## 5. Search spaces

- **Logistic Regression:** `C` (inverse regularisation strength) in {{0.01, 0.1, 1, 10}}, inside a pipeline with `StandardScaler`. {n_candidates['Logistic Regression']} configurations.
- **Random Forest:** `n_estimators` in {{200, 500}}, `max_depth` in {{None, 4, 8}}, `min_samples_leaf` in {{1, 2, 4}}, `max_features` in {{sqrt, log2}}. {n_candidates['Random Forest']} configurations.

## 6. Nested cross-validation results

Mean ± standard deviation over the {OUTER_FOLDS} outer folds. Each fold tunes hyperparameters on its own training data, so these numbers estimate performance on unseen data.

{nested_table}

## 7. Hyperparameters chosen in each outer fold

Stable choices across folds indicate a robust configuration. Frequent changes suggest the data cannot distinguish the options well.

{param_table}

## 8. Final tuned models (grid search on full training set)

{final_table}

## 9. Held-out test set results

Each model was evaluated once on the test set. "Tuned" uses the grid-search winner. "Default" is the untuned model from `train_models.py`, shown for comparison.

{test_table}

## 10. Model selection

Selected model: **{selected}**. It has the highest mean nested-CV ROC-AUC ({mean_auc[selected]:.3f}), compared with {mean_auc[runner_up]:.3f} for {runner_up}.

{gap_text}

The selected model is saved as `models/selected_model.joblib`. The tuned version of each model is saved as `models/tuned_<model>.joblib`.

## 11. Limitations

- **Small dataset:** about {X_train.shape[0] + X_test.shape[0]} patients. Metrics have wide uncertainty, which the fold standard deviations reflect.
- **Single source:** the Cleveland subset comes from one site and time period. External validation would be needed before clinical use.
- **Threshold:** the report uses 0.5. A deployment threshold should be chosen to match the cost of false negatives and false positives.
- **Calibration:** ROC-AUC measures ranking, not whether predicted probabilities are accurate. Calibration was not assessed.
- **Not a clinical tool:** this is a learning exercise and must not be used for medical decisions.
"""

    report_path = REPORT_DIR / "model_selection_report.md"
    report_path.write_text(report, encoding="utf-8")

    print("\n=== Nested CV (mean over outer folds) ===")
    print(nested_df.round(3).to_string())
    print("\n=== Test set ===")
    print(test_df.round(3).to_string())
    print(f"\nSelected model: {selected}")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
