"""Shared fixtures.

The unit tests use a small synthetic dataset written in the same format as the
UCI file (no header, '?' for missing values). This keeps them fast and lets
them run in CI without downloading the real data.
"""

import numpy as np
import pandas as pd
import pytest

from heart_pipeline import load_raw_dataset


@pytest.fixture
def raw_uci_file(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({
        "age": rng.integers(29, 78, n),
        "sex": rng.integers(0, 2, n),
        "cp": rng.integers(1, 5, n),
        "trestbps": rng.integers(94, 200, n),
        "chol": rng.integers(126, 564, n),
        "fbs": rng.integers(0, 2, n),
        "restecg": rng.integers(0, 3, n),
        "thalach": rng.integers(71, 202, n),
        "exang": rng.integers(0, 2, n),
        "oldpeak": rng.uniform(0, 6, n).round(1),
        "slope": rng.integers(1, 4, n),
        "ca": rng.integers(0, 4, n).astype(float),
        "thal": rng.choice([3, 6, 7], n).astype(float),
        "num": rng.integers(0, 5, n),
    })
    # Inject missing values, as in the real file
    df.loc[[3, 10], "ca"] = np.nan
    df.loc[[7], "thal"] = np.nan

    path = tmp_path / "processed.test.data"
    df.to_csv(path, header=False, index=False, na_rep="?")
    return path


@pytest.fixture
def raw_xy(raw_uci_file):
    return load_raw_dataset(raw_uci_file)
