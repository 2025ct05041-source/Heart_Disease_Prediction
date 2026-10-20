#!/usr/bin/env python3
"""
Prepare final ML features for the UCI Heart Disease (Cleveland) dataset.

Leakage-safe workflow:
  1. Stratified train/test split, so both sets keep the same class balance.
  2. Fit the encoder and scaler on the training split only.
  3. Apply the fitted transforms to the test split.

Feature handling:
  - Nominal (cp, restecg, slope, thal): one-hot encoded, first level dropped
    to avoid the dummy-variable trap.
  - Numeric (age, trestbps, chol, thalach, oldpeak, ca): standardised
    (zero mean, unit variance). 'ca' is an ordinal count, so it is scaled too.
  - Binary (sex, fbs, exang): already 0/1, passed through unchanged.

Inputs
  data/heart_disease/processed/heart_clean.csv

Outputs
  data/heart_disease/final/X_train.csv, X_test.csv, y_train.csv, y_test.csv
  models/feature_preprocessor.joblib   fitted transformer, reuse it on new data

Requires: pandas, numpy, scikit-learn, joblib
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

IN_FILE = Path("data/heart_disease/processed/heart_clean.csv")
OUT_DIR = Path("data/heart_disease/final")
MODEL_DIR = Path("models")

TARGET = "disease"
NOMINAL = ["cp", "restecg", "slope", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY = ["sex", "fbs", "exang"]
FEATURES = NOMINAL + NUMERIC + BINARY

RANDOM_STATE = 42
TEST_SIZE = 0.20


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("nominal",
             OneHotEncoder(drop="first", handle_unknown="ignore",
                           sparse_output=False),
             NOMINAL),
            ("numeric", StandardScaler(), NUMERIC),
            ("binary", "passthrough", BINARY),
        ],
        verbose_feature_names_out=False,
    )


def main() -> None:
    if not IN_FILE.exists():
        sys.exit(f"Input not found: {IN_FILE.resolve()}\n"
                 "Run preprocess_and_eda.py first.")

    df = pd.read_csv(IN_FILE)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        sys.exit(f"Missing expected columns: {missing}")

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    # 1. Split first, so no test information reaches the transformers.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    print("=== Split ===")
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"Disease rate  train: {y_train.mean():.1%}  test: {y_test.mean():.1%}")

    # 2. Fit on training data only, then 3. transform both splits.
    prep = build_preprocessor()
    X_train_arr = prep.fit_transform(X_train)
    X_test_arr = prep.transform(X_test)
    feature_names = prep.get_feature_names_out()

    X_train_out = pd.DataFrame(X_train_arr, columns=feature_names)
    X_test_out = pd.DataFrame(X_test_arr, columns=feature_names)

    # Sanity checks
    assert not np.isnan(X_train_arr).any() and not np.isnan(X_test_arr).any()
    assert X_train_arr.shape[1] == X_test_arr.shape[1] == len(feature_names)

    print("\n=== Features ===")
    print(f"{len(feature_names)} features: {', '.join(feature_names)}")

    print("\nScaled numeric features, training set (expect mean ~0, std ~1):")
    stats = X_train_out[NUMERIC].agg(["mean", "std"]).T.round(3)
    print(stats.to_string())

    # Save outputs
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_train_out.to_csv(OUT_DIR / "X_train.csv", index=False)
    X_test_out.to_csv(OUT_DIR / "X_test.csv", index=False)
    y_train.reset_index(drop=True).to_frame(TARGET).to_csv(
        OUT_DIR / "y_train.csv", index=False)
    y_test.reset_index(drop=True).to_frame(TARGET).to_csv(
        OUT_DIR / "y_test.csv", index=False)
    joblib.dump(prep, MODEL_DIR / "feature_preprocessor.joblib")

    print("\n=== Saved ===")
    for p in [OUT_DIR / "X_train.csv", OUT_DIR / "X_test.csv",
              OUT_DIR / "y_train.csv", OUT_DIR / "y_test.csv",
              MODEL_DIR / "feature_preprocessor.joblib"]:
        print(f"  {p}")
    print("\nDone. Use X_train/y_train to fit models and X_test/y_test to evaluate.")


if __name__ == "__main__":
    main()
