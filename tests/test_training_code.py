"""Unit tests for model construction, evaluation, and reproducibility."""

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from heart_pipeline import build_pipeline, make_split
from train_final_model import evaluate, selected_classifier


def test_selected_classifier_extracts_final_estimator(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    fitted = make_pipeline(StandardScaler(), LogisticRegression(C=0.5)).fit(X, y)
    path = tmp_path / "selected.joblib"
    joblib.dump(fitted, path)

    clf = selected_classifier(path)

    assert isinstance(clf, LogisticRegression)
    assert clf.get_params()["C"] == 0.5
    with pytest.raises(NotFittedError):
        check_is_fitted(clf)  # returns an unfitted copy


def test_selected_classifier_handles_bare_estimator(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    y = (X[:, 1] > 0).astype(int)
    rf = RandomForestClassifier(n_estimators=7, random_state=1).fit(X, y)
    path = tmp_path / "selected.joblib"
    joblib.dump(rf, path)

    clf = selected_classifier(path)

    assert isinstance(clf, RandomForestClassifier)
    assert clf.n_estimators == 7


def test_selected_classifier_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        selected_classifier(tmp_path / "does_not_exist.joblib")


def test_evaluate_returns_probability_metrics(raw_xy):
    X, y = raw_xy
    X_tr, X_te, y_tr, y_te = make_split(X, y)
    model = build_pipeline(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)

    metrics = evaluate(model, X_te, y_te)

    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values())


def test_training_is_deterministic(raw_xy):
    X, y = raw_xy

    def fit_predict():
        model = build_pipeline(RandomForestClassifier(n_estimators=50, random_state=42))
        return model.fit(X, y).predict_proba(X)

    np.testing.assert_array_equal(fit_predict(), fit_predict())
