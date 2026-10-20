#!/usr/bin/env python3
"""
Locate the source of the ONNX vs sklearn disagreement.

The pipeline has two parts, and each is exported and checked separately:

  1. Preprocessing (imputation, one-hot encoding, scaling), exported alone.
     Its output is compared with sklearn's transform() on the test set.
  2. Classifier, exported alone and fed the sklearn-preprocessed features.
     Its probabilities are compared with predict_proba().

If the preprocessing part disagrees, the fault is in the imputation or encoding
export. If only the classifier disagrees, the fault is in the tree export. The
script also lists the test rows with the largest disagreement, and whether
those rows contain missing values.

Usage (from the project folder that holds heart_pipeline.py):
  python diagnose_onnx.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from export_onnx import OPSET, onnx_inputs
from heart_pipeline import FEATURES, load_raw_dataset, make_split

PIPELINE_FILE = Path("models/final/heart_disease_pipeline.joblib")


def make_session(onnx_model) -> ort.InferenceSession:
    return ort.InferenceSession(onnx_model.SerializeToString(),
                                providers=["CPUExecutionProvider"])


def probability_output(session, feed) -> np.ndarray:
    names = [o.name for o in session.get_outputs()]
    outputs = dict(zip(names, session.run(None, feed)))
    proba_name = next(n for n in names if "probab" in n.lower())
    return np.asarray(outputs[proba_name])[:, 1]


def main() -> int:
    if not PIPELINE_FILE.exists():
        sys.exit(f"Missing {PIPELINE_FILE}. Run train_final_model.py first.")

    pipeline = joblib.load(PIPELINE_FILE)
    preprocess = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["model"]

    X, y = load_raw_dataset()
    _, X_test, _, _ = make_split(X, y)
    feed_raw = {name: X_test[name].to_numpy(np.float32).reshape(-1, 1)
                for name in FEATURES}

    # 1. Preprocessing alone
    print("1. Preprocessing (imputation, encoding, scaling)")
    pre_onnx = convert_sklearn(preprocess, initial_types=onnx_inputs(), target_opset=OPSET)
    pre_session = make_session(pre_onnx)
    onnx_features = pre_session.run(None, feed_raw)[0].astype(np.float64)
    sk_features = preprocess.transform(X_test)

    pre_diff = np.abs(onnx_features - sk_features)
    print(f"   max difference: {pre_diff.max():.2e}")
    if pre_diff.max() > 1e-4:
        column_names = preprocess.get_feature_names_out()
        worst_cols = np.argsort(-pre_diff.max(axis=0))[:5]
        for c in worst_cols:
            print(f"   column {column_names[c]!r}: max difference {pre_diff[:, c].max():.2e}")

    # 2. Classifier alone, on the sklearn-preprocessed features
    print("2. Classifier alone (fed sklearn-preprocessed features)")
    n_features = sk_features.shape[1]
    clf_onnx = convert_sklearn(
        classifier,
        initial_types=[("features", FloatTensorType([None, n_features]))],
        target_opset=OPSET,
        options={type(classifier): {"zipmap": False}},
    )
    clf_session = make_session(clf_onnx)
    sk_features_f32 = sk_features.astype(np.float32)
    onnx_clf_proba = probability_output(clf_session, {"features": sk_features_f32})
    sk_clf_proba = classifier.predict_proba(sk_features_f32)[:, 1]
    clf_diff = np.abs(onnx_clf_proba - sk_clf_proba)
    print(f"   max difference: {clf_diff.max():.2e}")

    # 3. Full pipeline: rows with the largest disagreement
    print("3. Worst-matching test rows (full pipeline vs ONNX pipeline)")
    full_onnx = convert_sklearn(pipeline, initial_types=onnx_inputs(), target_opset=OPSET,
                                options={type(classifier): {"zipmap": False}})
    full_session = make_session(full_onnx)
    onnx_full = probability_output(full_session, feed_raw)
    sk_full = pipeline.predict_proba(X_test)[:, 1]
    full_diff = np.abs(onnx_full - sk_full)

    for position in np.argsort(-full_diff)[:5]:
        row = X_test.iloc[position]
        has_missing = bool(row.isna().any())
        missing = [c for c in FEATURES if pd.isna(row[c])]
        print(f"   test row {X_test.index[position]}: sklearn {sk_full[position]:.4f}, "
              f"ONNX {onnx_full[position]:.4f}, difference {full_diff[position]:.2e}, "
              f"missing values: {missing if has_missing else 'none'}")

    print("\nInterpretation")
    print("  Preprocessing difference large, classifier small: fix the imputation or encoding export.")
    print("  Classifier difference large: the tree export disagrees; see the notes in the reply.")
    print("  Both small but full pipeline large: the parts disagree when chained; check the worst rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
