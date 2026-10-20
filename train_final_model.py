#!/usr/bin/env python3
"""
Train and save the final model as one end-to-end pipeline.

The classifier and its tuned hyperparameters come from the model selected in
tune_and_select_models.py (models/selected_model.joblib). It is placed in the
full preprocessing pipeline from heart_pipeline.py and trained on the raw
training split, so the saved artifact accepts raw patient data directly.

Outputs
  models/final/heart_disease_pipeline.joblib   the full pipeline (pickle format)
  models/final/metadata.json                   data hash, split, params, metrics, versions
  reports/reproducibility/reference_predictions.csv   predictions for the test set
  MLflow: experiment "heart-disease-final", model in the registry

Requires: the packages in requirements.txt
"""

import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

# Silence MLflow's Git warnings when Git is not on PATH. Must be set before mlflow import.
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from heart_pipeline import (FEATURES, NOMINAL, NUMERIC, BINARY, RANDOM_STATE,
                            RAW_FILE, TARGET, TEST_SIZE, build_pipeline,
                            load_raw_dataset, make_split, sha256_of)

SELECTED_FILE = Path("models/selected_model.joblib")
FINAL_DIR = Path("models/final")
PIPELINE_FILE = FINAL_DIR / "heart_disease_pipeline.joblib"
METADATA_FILE = FINAL_DIR / "metadata.json"
REPRO_DIR = Path("reports/reproducibility")
REFERENCE_FILE = REPRO_DIR / "reference_predictions.csv"
REQUIREMENTS_FILE = Path("requirements.txt")

MLFLOW_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "heart-disease-final"
MLFLOW_MODEL_NAME = "heart-disease-pipeline"


def selected_classifier(path: Path = SELECTED_FILE):
    """Return an unfitted copy of the selected classifier with its tuned params.

    The selected artifact may be a bare estimator or a pipeline (for example,
    scaler + logistic regression). Only the final classifier is kept, because
    the scaling is now handled by the full pipeline.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run tune_and_select_models.py first.")
    obj = joblib.load(path)
    estimator = obj.steps[-1][1] if isinstance(obj, Pipeline) else obj
    return clone(estimator)


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
    }


def main() -> None:
    X, y = load_raw_dataset(RAW_FILE)
    X_train, X_test, y_train, y_test = make_split(X, y)
    print(f"Raw rows: {len(X)} (kept with imputation, not dropped)")
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    clf = selected_classifier()
    clf_name = type(clf).__name__
    pipeline = build_pipeline(clf)
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    print(f"\nTest metrics for {clf_name} (full pipeline, raw input):")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.3f}")

    # Save the pipeline
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_FILE)
    print(f"\nSaved {PIPELINE_FILE}")

    # Reference predictions, used by verify_reproducibility.py
    REPRO_DIR.mkdir(parents=True, exist_ok=True)
    reference = pd.DataFrame({
        "row_index": X_test.index,
        "prob_disease": pipeline.predict_proba(X_test)[:, 1],
        "prediction": pipeline.predict(X_test),
    })
    reference.to_csv(REFERENCE_FILE, index=False)
    print(f"Saved {REFERENCE_FILE}")

    # Metadata: what data, what split, what model, what versions
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_file": str(RAW_FILE),
        "data_sha256": sha256_of(RAW_FILE),
        "target": f"{TARGET} = 1 if original num > 0 else 0",
        "features": {"all": FEATURES, "nominal": NOMINAL,
                     "numeric": NUMERIC, "binary": BINARY},
        "split": {"test_size": TEST_SIZE, "stratified": True,
                  "random_state": RANDOM_STATE,
                  "n_train": int(len(X_train)), "n_test": int(len(X_test))},
        "classifier": clf_name,
        "classifier_params": {k: repr(v) for k, v in clf.get_params().items()},
        "test_metrics": metrics,
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {METADATA_FILE}")

    # MLflow: log the pipeline with its requirements, and register it
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=f"final_{clf_name}") as run:
        mlflow.set_tags({"stage": "final", "classifier": clf_name})
        mlflow.log_params({"classifier": clf_name,
                           "data_sha256": metadata["data_sha256"],
                           "random_state": RANDOM_STATE,
                           "test_size": TEST_SIZE})
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_artifact(str(METADATA_FILE))
        signature = infer_signature(X_train, pipeline.predict(X_train))
        mlflow.sklearn.log_model(
            pipeline, artifact_path="model", signature=signature,
            input_example=X_train.head(3),
            pip_requirements=str(REQUIREMENTS_FILE),
            registered_model_name=MLFLOW_MODEL_NAME)
        print(f"\nMLflow run: {run.info.run_id}")
        print(f"Registered model: {MLFLOW_MODEL_NAME}")

    print("\nDone. Predict new patients with predict.py, "
          "and check reproducibility with verify_reproducibility.py.")


if __name__ == "__main__":
    main()