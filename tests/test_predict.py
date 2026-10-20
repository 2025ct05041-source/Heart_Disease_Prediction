"""Tests for the prediction command-line script (predict.py)."""

import sys

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import predict
from heart_pipeline import COLUMNS, build_pipeline


@pytest.fixture
def model_file(raw_xy, tmp_path):
    X, y = raw_xy
    path = tmp_path / "pipeline.joblib"
    joblib.dump(build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y), path)
    return path


@pytest.fixture
def patient_csv(raw_uci_file, tmp_path):
    df = pd.read_csv(raw_uci_file, names=COLUMNS, na_values="?").head(5)
    df = df.drop(columns="num")
    df.insert(0, "id", [f"P{i}" for i in range(5)])
    path = tmp_path / "patients.csv"
    df.to_csv(path, index=False)  # missing values are written as blanks
    return path


def run_predict(monkeypatch, model_file, args):
    monkeypatch.setattr(predict, "MODEL_FILE", model_file)
    monkeypatch.setattr(sys, "argv", ["predict.py", *args])
    return predict.main()


def test_output_has_expected_columns_and_ids(monkeypatch, model_file, patient_csv, tmp_path):
    out = tmp_path / "out.csv"

    assert run_predict(monkeypatch, model_file, [str(patient_csv), "-o", str(out)]) == 0

    result = pd.read_csv(out)
    assert list(result.columns) == ["id", "prob_disease", "prediction"]
    assert result["id"].tolist() == [f"P{i}" for i in range(5)]
    assert result["prediction"].isin([0, 1]).all()
    assert result["prob_disease"].between(0, 1).all()


def test_threshold_controls_flags(monkeypatch, model_file, patient_csv, tmp_path):
    flag_all = tmp_path / "all.csv"
    flag_none = tmp_path / "none.csv"

    run_predict(monkeypatch, model_file,
                [str(patient_csv), "-o", str(flag_all), "--threshold", "0.0"])
    run_predict(monkeypatch, model_file,
                [str(patient_csv), "-o", str(flag_none), "--threshold", "1.01"])

    assert pd.read_csv(flag_all)["prediction"].eq(1).all()
    assert pd.read_csv(flag_none)["prediction"].eq(0).all()


def test_missing_column_is_rejected(monkeypatch, model_file, patient_csv, tmp_path):
    bad = tmp_path / "bad.csv"
    pd.read_csv(patient_csv).drop(columns=["thal"]).to_csv(bad, index=False)

    with pytest.raises(SystemExit, match="missing required columns"):
        run_predict(monkeypatch, model_file, [str(bad)])
