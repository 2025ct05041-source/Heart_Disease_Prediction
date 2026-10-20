#!/usr/bin/env python3
"""
Export the final heart disease pipeline to ONNX and verify the export.

The ONNX graph contains the whole pipeline: imputation, one-hot encoding,
scaling and the classifier. Inputs are the 13 raw clinical features, so the
model can be run from any ONNX runtime without scikit-learn or pandas.

Precision
  The graph runs in float32. ONNX Runtime has no float64 implementation of the
  imputer operator, so a double-precision export cannot run. The float32
  export gives probabilities that differ from sklearn by up to about 0.01 for a
  few patients. The cause is split thresholds in the trees: float32 rounding can
  move a patient to a different leaf in some trees, and averaging over the
  forest turns that into a small probability shift. Labels are not affected.

Verification (on the held-out test set)
  1. Every predicted label matches the sklearn pipeline.
  2. Probabilities agree within PROBABILITY_TOLERANCE.
  3. ROC-AUC from the ONNX model matches sklearn within AUC_TOLERANCE.

Outputs
  models/final/heart_disease_pipeline.onnx
  reports/onnx_verification.json

Usage (from the project folder that holds heart_pipeline.py)
  python export_onnx.py

Requires: requirements-onnx.txt (skl2onnx, onnx, onnxruntime) plus requirements.txt
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.metrics import roc_auc_score

from heart_pipeline import FEATURES, load_raw_dataset, make_split

PIPELINE_FILE = Path("models/final/heart_disease_pipeline.joblib")
ONNX_FILE = Path("models/final/heart_disease_pipeline.onnx")
REPORT_FILE = Path("reports/onnx_verification.json")

OPSET = 17                  # supported by both skl2onnx 1.17 and onnxruntime 1.19
PROBABILITY_TOLERANCE = 2e-2  # observed float32 gap is about 1e-2 (see module docstring)
AUC_TOLERANCE = 5e-3


def onnx_inputs() -> list[tuple[str, FloatTensorType]]:
    """One named float32 input per raw feature, each a column vector."""
    return [(name, FloatTensorType([None, 1])) for name in FEATURES]


def export(pipeline) -> bytes:
    classifier = pipeline.named_steps["model"]
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=onnx_inputs(),
        target_opset=OPSET,
        # Return probabilities as a plain tensor, not a list of dicts (ZipMap)
        options={type(classifier): {"zipmap": False}},
    )
    return onnx_model.SerializeToString()


def score_onnx(session: ort.InferenceSession, frame: pd.DataFrame):
    """Return (labels, probability_of_disease) from the ONNX model."""
    feed = {name: frame[name].to_numpy(dtype=np.float32).reshape(-1, 1)
            for name in FEATURES}
    names = [o.name for o in session.get_outputs()]
    outputs = dict(zip(names, session.run(None, feed)))
    label_name = next(n for n in names if "label" in n.lower())
    proba_name = next(n for n in names if "probab" in n.lower())
    labels = np.asarray(outputs[label_name]).ravel().astype(int)
    probabilities = np.asarray(outputs[proba_name])
    return labels, probabilities[:, 1]


def main() -> int:
    if not PIPELINE_FILE.exists():
        sys.exit(f"Missing {PIPELINE_FILE}. Run train_final_model.py first.")

    pipeline = joblib.load(PIPELINE_FILE)
    X, y = load_raw_dataset()
    _, X_test, _, y_test = make_split(X, y)

    print("Converting pipeline to ONNX (float32)...")
    onnx_bytes = export(pipeline)
    ONNX_FILE.parent.mkdir(parents=True, exist_ok=True)
    ONNX_FILE.write_bytes(onnx_bytes)
    print(f"Saved {ONNX_FILE} ({len(onnx_bytes) / 1024:.1f} KB)")

    print("Verifying ONNX outputs against the sklearn pipeline...")
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    onnx_labels, onnx_proba = score_onnx(session, X_test)

    sk_proba = pipeline.predict_proba(X_test)[:, 1]
    sk_labels = pipeline.predict(X_test)

    max_diff = float(np.max(np.abs(onnx_proba - sk_proba)))
    label_mismatches = int(np.sum(onnx_labels != sk_labels))
    sk_auc = float(roc_auc_score(y_test, sk_proba))
    onnx_auc = float(roc_auc_score(y_test, onnx_proba))
    auc_diff = abs(onnx_auc - sk_auc)

    passed = (label_mismatches == 0
              and max_diff <= PROBABILITY_TOLERANCE
              and auc_diff <= AUC_TOLERANCE)

    report = {
        "onnx_file": str(ONNX_FILE),
        "onnx_size_kb": round(len(onnx_bytes) / 1024, 1),
        "opset": OPSET,
        "precision": "float32",
        "test_rows": int(len(X_test)),
        "label_mismatches": label_mismatches,
        "max_abs_probability_difference": max_diff,
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "sklearn_roc_auc": sk_auc,
        "onnx_roc_auc": onnx_auc,
        "roc_auc_difference": auc_diff,
        "auc_tolerance": AUC_TOLERANCE,
        "passed": passed,
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"  label mismatches: {label_mismatches} of {len(X_test)}")
    print(f"  max probability difference: {max_diff:.2e} (tolerance {PROBABILITY_TOLERANCE:.0e})")
    print(f"  ROC-AUC sklearn {sk_auc:.4f} vs ONNX {onnx_auc:.4f} (difference {auc_diff:.4f})")
    print(f"Saved {REPORT_FILE}")
    print("PASSED" if passed else "FAILED: ONNX output differs from the sklearn pipeline")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())