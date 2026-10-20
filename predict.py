#!/usr/bin/env python3
"""
Score new patients with the saved heart disease pipeline.

Input CSV: one row per patient, with the 13 feature columns named as in the
UCI dataset (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang,
oldpeak, slope, ca, thal). Extra columns are ignored. An optional 'id' column
is copied to the output. Missing values can be left blank or written as '?'.

Output CSV: prob_disease (probability of heart disease) and prediction (0 or 1).

Usage
  python predict.py new_patients.csv
  python predict.py new_patients.csv -o predictions.csv --threshold 0.4
"""

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from heart_pipeline import FEATURES

MODEL_FILE = Path("models/final/heart_disease_pipeline.joblib")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="CSV file of raw patient records")
    parser.add_argument("-o", "--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability at or above which a patient is flagged (default 0.5)")
    args = parser.parse_args()

    if not MODEL_FILE.exists():
        sys.exit(f"Model not found: {MODEL_FILE}. Run train_final_model.py first.")
    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}")

    df = pd.read_csv(args.input, na_values=["?", ""], skipinitialspace=True)

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        sys.exit(f"Input is missing required columns: {missing}")

    try:
        X = df[FEATURES].astype("float64")
    except ValueError as exc:
        sys.exit(f"Non-numeric value in a feature column: {exc}")

    pipeline = joblib.load(MODEL_FILE)
    proba = pipeline.predict_proba(X)[:, 1]

    out = pd.DataFrame({
        "prob_disease": proba.round(4),
        "prediction": (proba >= args.threshold).astype(int),
    })
    if "id" in df.columns:
        out.insert(0, "id", df["id"].to_numpy())

    out.to_csv(args.output, index=False)
    print(f"Scored {len(out)} patients. Flagged: {int(out['prediction'].sum())}. "
          f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
