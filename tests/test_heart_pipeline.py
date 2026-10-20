"""Unit tests for data loading, splitting, and preprocessing (heart_pipeline.py)."""

import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from heart_pipeline import (COLUMNS, FEATURES, NUMERIC, TARGET, TEST_SIZE,
                            build_pipeline, build_preprocessor,
                            load_raw_dataset, make_split, sha256_of)


# ----------------------------------------------------------------------------
# Loading and target definition
# ----------------------------------------------------------------------------
def test_load_raw_dataset_schema(raw_uci_file):
    X, y = load_raw_dataset(raw_uci_file)

    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == 60
    assert all(dtype == np.float64 for dtype in X.dtypes)
    assert y.name == TARGET
    assert set(np.unique(y)) <= {0, 1}


def test_question_marks_become_nan(raw_uci_file):
    X, _ = load_raw_dataset(raw_uci_file)

    assert X["ca"].isna().sum() == 2
    assert X["thal"].isna().sum() == 1
    assert X.drop(columns=["ca", "thal"]).isna().sum().sum() == 0


def test_target_is_binarised_from_num(raw_uci_file):
    raw = pd.read_csv(raw_uci_file, names=COLUMNS, na_values="?")
    _, y = load_raw_dataset(raw_uci_file)

    expected = (raw["num"] > 0).astype(int).to_numpy()
    np.testing.assert_array_equal(y.to_numpy(), expected)


# ----------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------
def test_split_sizes_and_no_overlap(raw_xy):
    X, y = raw_xy
    X_tr, X_te, _, _ = make_split(X, y)

    assert len(X_te) == round(TEST_SIZE * len(X))
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert len(X_tr) + len(X_te) == len(X)


def test_split_is_stratified(raw_xy):
    X, y = raw_xy
    _, _, y_tr, y_te = make_split(X, y)

    # One row in the 12-row test set is 0.083, so 0.1 is a safe tolerance
    assert abs(y_tr.mean() - y.mean()) < 0.1
    assert abs(y_te.mean() - y.mean()) < 0.1


def test_split_is_deterministic(raw_xy):
    X, y = raw_xy
    first = make_split(X, y)
    second = make_split(X, y)

    for left, right in zip(first, second):
        assert left.equals(right)


# ----------------------------------------------------------------------------
# Hashing
# ----------------------------------------------------------------------------
def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"heart disease" * 10_000)

    assert sha256_of(path) == hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
def test_preprocessor_removes_all_missing_values(raw_xy):
    X, y = raw_xy
    assert X.isna().any().any(), "fixture should contain missing values"

    Xt = build_preprocessor().fit_transform(X, y)

    assert Xt.shape[0] == len(X)
    assert not np.isnan(Xt).any()


def test_preprocessor_learns_from_training_data_only(raw_xy):
    X, y = raw_xy
    X_tr, _, y_tr, _ = make_split(X, y)

    pre = build_preprocessor().fit(X_tr, y_tr)
    scaler = pre.named_transformers_["numeric"].named_steps["scale"]

    # The scaler should match the training data after median imputation,
    # with no information from the test rows.
    imputed_train = X_tr[NUMERIC].fillna(X_tr[NUMERIC].median())
    np.testing.assert_allclose(scaler.mean_, imputed_train.mean().to_numpy(),
                               rtol=1e-8, atol=1e-8)


def test_unseen_category_is_encoded_as_zeros(raw_xy):
    X, y = raw_xy
    X_tr, X_te, _, _ = make_split(X, y)

    pre = build_preprocessor().fit(X_tr)
    new_patient = X_te.head(1).copy()
    new_patient["thal"] = 5.0  # never seen in training (only 3, 6, 7 occur)

    out = pre.transform(new_patient)
    names = pre.get_feature_names_out()
    thal_cols = [i for i, name in enumerate(names) if name.startswith("thal_")]

    assert thal_cols, "expected one-hot columns for thal"
    assert np.all(out[0, thal_cols] == 0)


def test_pipeline_predicts_rows_with_missing_values(raw_xy):
    X, y = raw_xy
    X_tr, X_te, y_tr, _ = make_split(X, y)

    pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=0))
    pipe.fit(X_tr, y_tr)

    proba = pipe.predict_proba(X_te)
    assert proba.shape == (len(X_te), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(np.unique(pipe.predict(X_te))) <= {0, 1}


def test_pipeline_scores_single_patient_with_missing_value(raw_xy):
    X, y = raw_xy
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)

    patient = X[X["ca"].isna()].head(1)
    assert len(patient) == 1

    prob = pipe.predict_proba(patient)[0, 1]
    assert 0.0 <= prob <= 1.0


def test_pipeline_survives_joblib_roundtrip(raw_xy, tmp_path):
    X, y = raw_xy
    pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=0)).fit(X, y)

    path = tmp_path / "pipeline.joblib"
    joblib.dump(pipe, path)
    loaded = joblib.load(path)

    np.testing.assert_array_equal(pipe.predict_proba(X), loaded.predict_proba(X))
