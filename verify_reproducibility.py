#!/usr/bin/env python3
"""
Verify that the saved model can be reproduced exactly.

Checks
  1. The raw data file matches the SHA-256 hash recorded at training time.
  2. The library versions match the recorded ones (warns on a mismatch).
  3. The saved pipeline reproduces the reference predictions.
  4. Retraining from scratch with the same seed reproduces the same predictions.

Exit code 0 means all checks passed. Non-zero means something differs.

Run after train_final_model.py:
  python verify_reproducibility.py
"""

import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

from heart_pipeline import (RAW_FILE, build_pipeline, load_raw_dataset,
                            make_split, sha256_of)
from train_final_model import (METADATA_FILE, PIPELINE_FILE, REFERENCE_FILE,
                               selected_classifier)

TOLERANCE = 1e-9


def main() -> int:
    failures = []

    for path in [METADATA_FILE, PIPELINE_FILE, REFERENCE_FILE]:
        if not path.exists():
            sys.exit(f"Missing {path}. Run train_final_model.py first.")

    meta = json.loads(METADATA_FILE.read_text(encoding="utf-8"))

    # 1. Data hash
    print("1. Data file hash")
    current_hash = sha256_of(RAW_FILE)
    ok = current_hash == meta["data_sha256"]
    print(f"   {'PASS' if ok else 'FAIL'}: {current_hash[:16]}... "
          f"(recorded {meta['data_sha256'][:16]}...)")
    if not ok:
        failures.append("data hash")

    # 2. Library versions
    print("2. Library versions")
    current = {"scikit-learn": sklearn.__version__, "numpy": np.__version__,
               "pandas": pd.__version__}
    for lib, version in current.items():
        recorded = meta["library_versions"].get(lib)
        same = recorded == version
        print(f"   {'OK  ' if same else 'WARN'} {lib}: {version} (recorded {recorded})")
    # Version differences are warnings only. Results can still match.

    # Load data and split exactly as in training
    X, y = load_raw_dataset(RAW_FILE)
    X_train, X_test, y_train, y_test = make_split(X, y)
    reference = pd.read_csv(REFERENCE_FILE)

    # 3. Saved pipeline vs reference predictions
    print("3. Saved pipeline reproduces reference predictions")
    saved = joblib.load(PIPELINE_FILE)
    saved_proba = saved.predict_proba(X_test)[:, 1]
    diff = np.max(np.abs(saved_proba - reference["prob_disease"].to_numpy()))
    same_labels = np.array_equal(saved.predict(X_test), reference["prediction"].to_numpy())
    ok = diff <= TOLERANCE and same_labels
    print(f"   {'PASS' if ok else 'FAIL'}: max probability difference = {diff:.2e}, "
          f"labels identical = {same_labels}")
    if not ok:
        failures.append("saved pipeline predictions")

    # 4. Retrain from scratch and compare
    print("4. Retraining from scratch reproduces the same predictions")
    fresh = build_pipeline(selected_classifier())
    fresh.fit(X_train, y_train)
    fresh_proba = fresh.predict_proba(X_test)[:, 1]
    diff = np.max(np.abs(fresh_proba - saved_proba))
    ok = diff <= TOLERANCE
    print(f"   {'PASS' if ok else 'FAIL'}: max probability difference = {diff:.2e}")
    if not ok:
        failures.append("retraining")

    print()
    if failures:
        print(f"FAILED checks: {', '.join(failures)}")
        return 1
    print("All reproducibility checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
