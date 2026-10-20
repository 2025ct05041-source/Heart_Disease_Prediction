#!/usr/bin/env python3
"""
Clean, preprocess, and explore the UCI Heart Disease (Cleveland) dataset.

Steps
  1. Load the raw file and report missing values.
  2. Clean: drop rows with missing values and duplicates, cast types,
     and binarise the target (0 = no disease, 1 = disease, from num > 0).
  3. Encode: one-hot encode nominal categorical features for modelling.
  4. EDA: class balance, distributions, boxplots, categorical breakdowns,
     target correlations, and a correlation heatmap.

Outputs
  data/heart_disease/processed/heart_model.csv   encoded data for modelling
  data/heart_disease/processed/heart_clean.csv   cleaned data with readable labels
  reports/figures/*.png                          EDA figures

Requires: pandas, numpy, matplotlib, seaborn (>= 0.13)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DATA_FILE = Path("data/heart_disease/processed.cleveland.data")
PROC_DIR = Path("data/heart_disease/processed")
FIG_DIR = Path("reports/figures")

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

NOMINAL = ["cp", "restecg", "slope", "thal"]          # one-hot encoded
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]

NUMERIC_TITLES = {
    "age": "Age (years)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "thalach": "Max heart rate achieved (bpm)",
    "oldpeak": "ST depression (oldpeak)",
    "ca": "Major vessels coloured (0-3)",
}

# Human-readable labels for the EDA plots (codes follow the UCI documentation)
LABELS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina",
           3: "Non-anginal", 4: "Asymptomatic"},
    "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
    "exang": {0: "No", 1: "Yes"},
    "fbs": {0: "<= 120 mg/dl", 1: "> 120 mg/dl"},
}

CATEGORICAL_TITLES = {
    "sex": "Sex",
    "cp": "Chest pain type",
    "restecg": "Resting ECG",
    "slope": "ST segment slope",
    "thal": "Thalassemia",
    "exang": "Exercise-induced angina",
    "fbs": "Fasting blood sugar",
}

CLASS_NAMES = ["No disease", "Disease"]
PALETTE = {"No disease": "#4C72B0", "Disease": "#C44E52"}

sns.set_theme(style="whitegrid", context="notebook", palette="deep")


# ----------------------------------------------------------------------------
# 1. Load and inspect
# ----------------------------------------------------------------------------
def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"Data file not found: {path.resolve()}\n"
                 "Run download_heart_disease.py first.")
    # The UCI file has no header and marks missing values with '?'
    return pd.read_csv(path, names=COLUMNS, na_values="?")


def report_missing(df: pd.DataFrame) -> None:
    print("\n=== Raw data ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("No missing values.")
    else:
        print("Missing values per column:")
        print(missing.to_string())
        print(f"Rows with any missing value: {df.isna().any(axis=1).sum()}")


# ----------------------------------------------------------------------------
# 2. Clean
# ----------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    n_before = len(df)

    # Missing values are rare here (about 2% of rows, in 'ca' and 'thal').
    # Dropping them is safe. For larger datasets, impute with the median
    # (numeric) or the mode (categorical) inside a train-only pipeline.
    df = df.dropna().copy()
    print(f"\nDropped {n_before - len(df)} rows with missing values.")

    n_dup = df.duplicated().sum()
    df = df.drop_duplicates()
    print(f"Dropped {n_dup} duplicate rows.")

    # Integer-coded columns: restore integer dtype after dropna()
    int_cols = [c for c in COLUMNS if c not in ("oldpeak", "num")]
    df = df.astype({c: "int64" for c in int_cols})

    # Binary target: 0 = no disease; 1-4 (severity) = disease
    df["disease"] = (df["num"] > 0).astype(int)
    df = df.drop(columns="num")

    # Sanity checks
    assert df.isna().sum().sum() == 0, "Missing values remain after cleaning"
    print(f"Clean dataset: {len(df)} rows (from {n_before}).")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 3. Encode
# ----------------------------------------------------------------------------
def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Model-ready frame: nominal features one-hot encoded.

    - sex, fbs, exang are already binary (0/1).
    - cp, restecg, slope, thal are nominal, so they are one-hot encoded.
      drop_first=True avoids the dummy-variable trap for linear models.
    - ca is an ordinal count (0-3) and stays numeric.
    Scaling is intentionally left to the modelling step, fitted on training
    data only, to avoid leakage.
    """
    return pd.get_dummies(df, columns=NOMINAL, prefix=NOMINAL,
                          drop_first=True, dtype=int)


def add_readable_labels(df: pd.DataFrame) -> pd.DataFrame:
    """EDA frame with human-readable category names (not used for modelling)."""
    out = df.copy()
    for col, mapping in LABELS.items():
        out[f"{col}_label"] = out[col].map(mapping)
    out["diagnosis"] = out["disease"].map({0: CLASS_NAMES[0], 1: CLASS_NAMES[1]})
    return out


# ----------------------------------------------------------------------------
# 4. EDA
# ----------------------------------------------------------------------------
def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_class_balance(df: pd.DataFrame) -> None:
    counts = df["diagnosis"].value_counts().reindex(CLASS_NAMES)
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index,
                palette=PALETTE, legend=False, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v}\n({v / total:.1%})", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set(title="Class balance", xlabel="", ylabel="Number of patients")
    save(fig, "01_class_balance.png")


def plot_numeric_histograms(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, col in zip(axes.ravel(), NUMERIC):
        sns.histplot(data=df, x=col, hue="diagnosis", kde=True,
                     stat="density", common_norm=False, element="step",
                     alpha=0.35, palette=PALETTE, ax=ax)
        ax.set(title=NUMERIC_TITLES[col], xlabel="", ylabel="Density")
    fig.suptitle("Distributions of numeric features by diagnosis", y=1.02,
                 fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, "02_numeric_histograms.png")


def plot_numeric_boxplots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, col in zip(axes.ravel(), NUMERIC):
        sns.boxplot(data=df, x="diagnosis", y=col, hue="diagnosis",
                    order=CLASS_NAMES, palette=PALETTE, legend=False, ax=ax)
        ax.set(title=NUMERIC_TITLES[col], xlabel="", ylabel="")
    fig.suptitle("Numeric features by diagnosis (boxplots)", y=1.02,
                 fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, "03_numeric_boxplots.png")


def plot_categorical_counts(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.ravel()
    for ax, col in zip(axes, CATEGORICAL_TITLES):
        order = list(LABELS[col].values())
        sns.countplot(data=df, x=f"{col}_label", hue="diagnosis",
                      order=order, hue_order=CLASS_NAMES, palette=PALETTE,
                      ax=ax)
        ax.set(title=CATEGORICAL_TITLES[col], xlabel="", ylabel="Patients")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="", fontsize=8)
    axes[-1].axis("off")  # 7 features in an 8-cell grid
    fig.suptitle("Categorical features by diagnosis", y=1.01,
                 fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, "04_categorical_counts.png")


def plot_target_correlations(model_df: pd.DataFrame) -> None:
    corr_with_target = (model_df.corr()["disease"]
                        .drop("disease").sort_values())
    colors = np.where(corr_with_target > 0, PALETTE["Disease"],
                      PALETTE["No disease"])

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(corr_with_target.index, corr_with_target.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title="Correlation of each feature with heart disease",
           xlabel="Pearson correlation with disease")
    for y, v in enumerate(corr_with_target.values):
        ax.text(v + (0.01 if v >= 0 else -0.01), y, f"{v:.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_xlim(-1, 1)
    save(fig, "05_target_correlations.png")


def plot_correlation_heatmap(model_df: pd.DataFrame) -> None:
    corr = model_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))  # hide the redundant half

    size = max(9, 0.6 * len(corr))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=0.4, square=True,
                cbar_kws={"shrink": 0.7, "label": "Pearson r"}, ax=ax)
    ax.set_title("Feature correlation heatmap", fontsize=16,
                 fontweight="bold", pad=12)
    save(fig, "06_correlation_heatmap.png")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    raw = load_raw(DATA_FILE)
    report_missing(raw)

    print("\n=== Summary statistics (raw) ===")
    print(raw.describe().T.round(2).to_string())

    clean_df = clean(raw)
    model_df = encode(clean_df)
    eda_df = add_readable_labels(clean_df)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(PROC_DIR / "heart_model.csv", index=False)
    eda_df.to_csv(PROC_DIR / "heart_clean.csv", index=False)
    print(f"\nSaved {PROC_DIR / 'heart_model.csv'} "
          f"({model_df.shape[1] - 1} features + target)")
    print(f"Saved {PROC_DIR / 'heart_clean.csv'}")

    print("\n=== Class balance ===")
    print(eda_df["diagnosis"].value_counts().to_string())

    print("\n=== EDA figures ===")
    plot_class_balance(eda_df)
    plot_numeric_histograms(eda_df)
    plot_numeric_boxplots(eda_df)
    plot_categorical_counts(eda_df)
    plot_target_correlations(model_df)
    plot_correlation_heatmap(model_df)

    print("\nDone.")


if __name__ == "__main__":
    main()
