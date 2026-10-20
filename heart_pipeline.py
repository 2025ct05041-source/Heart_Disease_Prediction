#!/usr/bin/env python3
"""
Reusable end-to-end preprocessing for the UCI Heart Disease (Cleveland) dataset.

Everything that turns raw data into model inputs lives here, in one sklearn
Pipeline, so the same steps run in training, evaluation, and prediction:

  raw CSV --> imputation --> one-hot encoding / scaling --> classifier

Why this design helps reproducibility
  - Imputation, encoding and scaling are learned from the training data only
    and stored inside the fitted pipeline. New data is transformed with exactly
    the same parameters, with no manual cleaning steps to repeat.
  - Missing values are imputed rather than dropped, so the pipeline works on
    any row, including a single new patient.
  - Column lists are defined once, here, and imported everywhere else.

Usage from other scripts
  from heart_pipeline import load_raw_dataset, make_split, build_pipeline
"""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Schema and configuration (single source of truth)
# ----------------------------------------------------------------------------
RAW_FILE = Path("data/heart_disease/processed.cleveland.data")

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

NOMINAL = ["cp", "restecg", "slope", "thal"]        # one-hot encoded
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]  # scaled
BINARY = ["sex", "fbs", "exang"]                    # already 0/1
FEATURES = NOMINAL + NUMERIC + BINARY

TARGET = "disease"   # 1 if the original 'num' is greater than 0, else 0
CLASS_NAMES = {0: "No disease", 1: "Disease"}

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ----------------------------------------------------------------------------
# Data loading and splitting
# ----------------------------------------------------------------------------
def load_raw_dataset(path: Path = RAW_FILE):
    """Load the raw UCI file. Returns (X, y), with missing values kept as NaN.

    The UCI file has no header and marks missing values with '?'.
    Features are returned as float64 so that integer and float inputs are
    encoded identically.
    """
    df = pd.read_csv(path, names=COLUMNS, na_values="?")
    X = df[FEATURES].astype("float64")
    y = (df["num"] > 0).astype(int).rename(TARGET)
    return X, y


def make_split(X: pd.DataFrame, y: pd.Series):
    """Stratified, seeded train/test split. Use this everywhere so the same
    rows always land in the same split."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                            random_state=RANDOM_STATE)


def sha256_of(path: Path) -> str:
    """Fingerprint a file, so a run can prove which data it used."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Column-wise preprocessing, learned from training data only.

    nominal : most-frequent imputation, then one-hot encoding (first level dropped)
    numeric : median imputation, then standardisation
    binary  : most-frequent imputation, then passthrough
    Unseen categories at prediction time are encoded as all zeros, not an error.
    """
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore",
                                 sparse_output=False)),
    ])
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    binary = SimpleImputer(strategy="most_frequent")

    return ColumnTransformer(
        transformers=[
            ("nominal", nominal, NOMINAL),
            ("numeric", numeric, NUMERIC),
            ("binary", binary, BINARY),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(classifier) -> Pipeline:
    """Full pipeline: raw features in, class prediction out."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", classifier),
    ])
