#!/usr/bin/env python3
"""
Experiment tracking with MLflow for the UCI Heart Disease classifiers.

Run structure (experiment "heart-disease-classification")

  baseline_<model>            untuned models from train_models.py: parameters,
                              test metrics, ROC and confusion-matrix plots, model

  tuning_<model>              one parent run per model family
    params                    search space, CV design, data shape, library versions
    metrics                   nested-CV per-fold scores (step = fold) and mean/std
    cfg_<NNN> (nested child)  one child run per hyperparameter configuration,
                              with its parameters and 5-fold CV metrics
    best_*                    best configuration from the full-training grid search
    test_*                    held-out test metrics, including confusion counts
    plots                     CV ROC-AUC by configuration, test ROC, confusion matrix
    artifacts                 tuning table, chosen hyperparameters per fold, model

  model_selection_summary     comparison plots, selection decision, report,
                              report figures; selected model is registered

Usage
  python track_experiments.py
  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
  then open http://127.0.0.1:5000

Prerequisite: run prepare_features.py first. Running train_models.py first
adds the baseline runs. Running tune_and_select_models.py first adds its
report, which is logged as an artifact.

The tuning step repeats the nested cross-validation from
tune_and_select_models.py, so results are identical and the runs are
self-contained. Expect a few minutes.

Requires: mlflow, pandas, numpy, matplotlib, scikit-learn, joblib
"""

import json
import os
from pathlib import Path

# MLflow records Git metadata when Git is available. Without Git on PATH it prints
# long warnings, which are harmless. This must be set before mlflow is imported.
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from tune_and_select_models import (INNER_FOLDS, LABELS, OUTER_FOLDS, PRIMARY,
                                    RANDOM_STATE, SCORING, load_data,
                                    nested_cv, search_spaces, slug,
                                    test_metrics, tune_on_full_train)

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "heart-disease-classification"
REGISTERED_MODEL = "heart-disease-classifier"

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")
FIG_DIR = REPORT_DIR / "figures"
CLASS_NAMES = ["No disease", "Disease"]


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def config_bar_plot(cv_df: pd.DataFrame, name: str) -> plt.Figure:
    d = cv_df.sort_values("mean_test_roc_auc")
    labels = [", ".join(f"{k.split('__')[-1]}={v}" for k, v in p.items())
              for p in d["params"]]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(d))))
    ax.barh(range(len(d)), d["mean_test_roc_auc"],
            xerr=d["std_test_roc_auc"], color="#4C72B0", ecolor="grey",
            capsize=2)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(labels, fontsize=7)
    low = max(0.0, d["mean_test_roc_auc"].min() - 0.05)
    ax.set_xlim(low, 1.0)
    ax.set(xlabel="Mean inner-CV ROC-AUC (± std)",
           title=f"{name}: ROC-AUC by hyperparameter configuration")
    fig.tight_layout()
    return fig


def log_test_plots(model, X_test, y_test, label: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=label, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_title(f"ROC curve, test set: {label}")
    mlflow.log_figure(fig, "plots/test_roc_curve.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=CLASS_NAMES, cmap="Blues",
        colorbar=False, ax=ax)
    ax.set_title(f"Confusion matrix, test set: {label}")
    mlflow.log_figure(fig, "plots/test_confusion_matrix.png")
    plt.close(fig)


def log_sklearn_model(model, X_train: pd.DataFrame) -> None:
    signature = infer_signature(X_train, model.predict(X_train))
    mlflow.sklearn.log_model(model, artifact_path="model",
                             signature=signature,
                             input_example=X_train.head(3))


def log_simple_params(params: dict) -> dict:
    """MLflow stores parameters as strings; truncate to stay within limits."""
    return {k: str(v)[:500] for k, v in params.items()}


# ----------------------------------------------------------------------------
# Run builders
# ----------------------------------------------------------------------------
def track_tuning(name, estimator, grid, n_candidates, X_train, y_train,
                 X_test, y_test):
    """One parent run per model family, with a nested child run per config."""
    with mlflow.start_run(run_name=f"tuning_{slug(name)}") as parent:
        mlflow.set_tags({"model_family": name, "stage": "tuning"})
        mlflow.log_params(log_simple_params({
            "model": name,
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "primary_metric": PRIMARY,
            "random_state": RANDOM_STATE,
            "n_candidates": n_candidates,
            "search_space": grid,
            "train_rows": len(X_train),
            "n_features": X_train.shape[1],
            "sklearn_version": sklearn.__version__,
        }))

        # 1. Nested CV: outer folds as steps, plus mean and std
        scores, chosen = nested_cv(estimator, grid, X_train, y_train)
        for metric in SCORING:
            for fold, value in enumerate(scores[metric], start=1):
                mlflow.log_metric(f"nested_{metric}", float(value), step=fold)
            mlflow.log_metric(f"nested_{metric}_mean", float(np.mean(scores[metric])))
            mlflow.log_metric(f"nested_{metric}_std", float(np.std(scores[metric])))
        mlflow.log_text(json.dumps(chosen, indent=2, default=str),
                        "nested_cv/chosen_params_per_fold.json")

        # 2. Grid search on the full training set
        search = tune_on_full_train(estimator, grid, X_train, y_train)
        cv_df = pd.DataFrame(search.cv_results_)
        mlflow.log_params(log_simple_params(
            {f"best_{k.split('__')[-1]}": v for k, v in search.best_params_.items()}))
        mlflow.log_metric("best_inner_cv_roc_auc", float(search.best_score_))

        # 3. One child run per configuration
        for i, row in cv_df.iterrows():
            with mlflow.start_run(run_name=f"cfg_{i:03d}", nested=True):
                mlflow.set_tag("rank_by_roc_auc", str(int(row["rank_test_roc_auc"])))
                mlflow.log_params(log_simple_params(row["params"]))
                for metric in SCORING:
                    mlflow.log_metric(f"cv_{metric}_mean",
                                      float(row[f"mean_test_{metric}"]))
                    mlflow.log_metric(f"cv_{metric}_std",
                                      float(row[f"std_test_{metric}"]))

        # 4. Artifacts and plots for the tuning run
        REPORT_DIR.mkdir(exist_ok=True)
        table_path = REPORT_DIR / f"tuning_{slug(name)}.csv"
        cv_df.to_csv(table_path, index=False)
        mlflow.log_artifact(str(table_path), artifact_path="tuning")

        fig = config_bar_plot(cv_df, name)
        mlflow.log_figure(fig, "plots/cv_roc_auc_by_config.png")
        plt.close(fig)

        # 5. Held-out test evaluation of the tuned model
        best = search.best_estimator_
        metrics = test_metrics(best, X_test, y_test)
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in metrics.items()})
        log_test_plots(best, X_test, y_test, f"tuned {name}")
        log_sklearn_model(best, X_train)

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(best, MODEL_DIR / f"tuned_{slug(name)}.joblib")

        return {"run_id": parent.info.run_id, "nested": scores,
                "test": metrics, "best_params": search.best_params_}


def track_baseline(name, X_train, X_test, y_test):
    path = MODEL_DIR / f"{slug(name)}.joblib"
    if not path.exists():
        print(f"Skipping baseline for {name}: {path} not found "
              "(run train_models.py to create it).")
        return None

    model = joblib.load(path)
    with mlflow.start_run(run_name=f"baseline_{slug(name)}") as run:
        mlflow.set_tags({"model_family": name, "stage": "baseline"})
        mlflow.log_params(log_simple_params(
            {"model": name, "variant": "default", **model.get_params(deep=False)}))
        metrics = test_metrics(model, X_test, y_test)
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in metrics.items()})
        log_test_plots(model, X_test, y_test, f"default {name}")
        log_sklearn_model(model, X_train)
        return {"run_id": run.info.run_id, "test": metrics}


def track_summary(results, baselines, selected):
    with mlflow.start_run(run_name="model_selection_summary") as run:
        mlflow.set_tags({"stage": "model_selection"})
        mlflow.log_params({"selected_model": selected,
                           "selection_metric": f"nested_cv_{PRIMARY}_mean",
                           "selected_run_id": results[selected]["run_id"]})

        for name, res in results.items():
            mlflow.log_metric(f"{slug(name)}_nested_roc_auc_mean",
                              float(np.mean(res["nested"][PRIMARY])))
            mlflow.log_metric(f"{slug(name)}_test_roc_auc",
                              float(res["test"][PRIMARY]))

        # Nested-CV comparison (per-fold spread for every metric)
        metric_keys = list(SCORING)
        fig, axes = plt.subplots(1, len(metric_keys), figsize=(4 * len(metric_keys), 4.5),
                                 sharey=True)
        for ax, metric in zip(axes, metric_keys):
            data = [results[n]["nested"][metric] for n in results]
            ax.boxplot(data, tick_labels=list(results))
            ax.set_title(LABELS[metric])
            ax.tick_params(axis="x", rotation=15)
        fig.suptitle("Nested-CV scores per outer fold", fontweight="bold")
        fig.tight_layout()
        mlflow.log_figure(fig, "plots/nested_cv_comparison.png")
        plt.close(fig)

        # Test-set comparison: tuned and baseline models side by side
        rows = {f"{n} (tuned)": results[n]["test"] for n in results}
        for n, b in baselines.items():
            if b is not None:
                rows[f"{n} (default)"] = b["test"]
        fig, ax = plt.subplots(figsize=(10, 5))
        width = 0.8 / len(rows)
        x = np.arange(len(metric_keys))
        for i, (label, m) in enumerate(rows.items()):
            ax.bar(x + i * width, [m[k] for k in metric_keys], width, label=label)
        ax.set_xticks(x + width * (len(rows) - 1) / 2)
        ax.set_xticklabels([LABELS[k] for k in metric_keys])
        ax.set(ylim=(0, 1), ylabel="Score", title="Held-out test set comparison")
        ax.legend(fontsize=8)
        fig.tight_layout()
        mlflow.log_figure(fig, "plots/test_comparison.png")
        plt.close(fig)

        # Existing report and figures from earlier steps
        report = REPORT_DIR / "model_selection_report.md"
        if report.exists():
            mlflow.log_artifact(str(report), artifact_path="report")
        else:
            print("No model_selection_report.md yet (run tune_and_select_models.py "
                  "to create it).")
        if FIG_DIR.exists() and any(FIG_DIR.iterdir()):
            mlflow.log_artifacts(str(FIG_DIR), artifact_path="report_figures")

        return run.info.run_id


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    X_train, X_test, y_train, y_test = load_data()

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    spaces = search_spaces()
    results = {}
    for name, (estimator, grid) in spaces.items():
        n_candidates = int(np.prod([len(v) for v in grid.values()]))
        print(f"\n=== Tracking tuning: {name} ({n_candidates} configurations) ===")
        results[name] = track_tuning(name, estimator, grid, n_candidates,
                                     X_train, y_train, X_test, y_test)
        print(f"  Nested CV ROC-AUC: {np.mean(results[name]['nested'][PRIMARY]):.3f}")
        print(f"  Test ROC-AUC:      {results[name]['test'][PRIMARY]:.3f}")

    print("\n=== Tracking baselines ===")
    baselines = {name: track_baseline(name, X_train, X_test, y_test)
                 for name in spaces}

    # Selection: highest mean nested-CV ROC-AUC
    selected = max(results,
                   key=lambda n: np.mean(results[n]["nested"][PRIMARY]))
    print(f"\nSelected model: {selected}")

    print("\n=== Model selection summary ===")
    summary_run_id = track_summary(results, baselines, selected)

    # Register the selected model and tag it in the Model Registry
    client = mlflow.MlflowClient()
    model_uri = f"runs:/{results[selected]['run_id']}/model"
    version = mlflow.register_model(model_uri, REGISTERED_MODEL)
    client.set_tag(results[selected]["run_id"], "selected", "true")
    client.set_model_version_tag(REGISTERED_MODEL, version.version,
                                 "model_family", selected)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(joblib.load(MODEL_DIR / f"tuned_{slug(selected)}.joblib"),
                MODEL_DIR / "selected_model.joblib")

    print(f"\nRegistered '{REGISTERED_MODEL}' version {version.version}")
    print(f"Summary run: {summary_run_id}")
    print("\nView the results with:")
    print(f"  mlflow ui --backend-store-uri {TRACKING_URI} --port 5000")
    print("then open http://127.0.0.1:5000")


if __name__ == "__main__":
    main()