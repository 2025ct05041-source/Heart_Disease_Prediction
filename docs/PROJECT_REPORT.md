# Heart Disease Prediction: An End-to-End MLOps Pipeline

| | |
|---|---|
| **Course** | AIMLCZG523 - MLOps |
| **Author** | `KALAIARASI M, 2025CT05041` |
| **Date** | `20 October 2026` |
| **Repository** | `https://github.com/2025ct05041-source/Heart_Disease_Prediction` |
| **Dataset** | UCI Heart Disease, Cleveland subset (`processed.cleveland.data`) |

> **Note on this document.** Items in `[square brackets]` or marked **TBD** must be filled in from your own run before submission. The methods, code paths and setup steps describe the delivered code. Numerical results come from running `train_final_model.py`, `tune_and_select_models.py` and `track_experiments.py`, which you should copy into Section 9.

---

## 1. Executive summary

This project builds a binary classifier that predicts the presence of heart disease from 13 clinical measurements. It covers the full machine-learning lifecycle: data acquisition, cleaning and exploratory analysis, leakage-safe feature engineering, two model families with nested cross-validation, experiment tracking in MLflow, a reproducible saved pipeline, a containerised FastAPI service with logging and Prometheus metrics, automated CI with linting, tests and training, and deployment to a local Kubernetes cluster with endpoint verification.

Headline result (test set, 61 held-out patients): **TBD**. The selected model is **TBD**, chosen by nested-cross-validation ROC-AUC.

The classifier is a learning exercise. It has not been validated on external data and must not be used for clinical decisions.

---

## 2. Problem and data

**Task.** Binary classification: patients with a heart-disease diagnosis (`num > 0`, the UCI severity levels 1 to 4 combined) versus those without (`num = 0`).

**Source.** The UCI Machine Learning Repository, Heart Disease dataset (Detrano et al., 1989), Cleveland subset. The file has 303 patients, 13 features and one target. Missing values are marked `?`. Two features have missing values: `ca` (4 rows) and `thal` (2 rows), so 6 rows (2%) are affected.

| Feature | Description | Type |
|---|---|---|
| `age` | Age in years | numeric |
| `sex` | 0 female, 1 male | binary |
| `cp` | Chest pain type (1 to 4) | nominal |
| `trestbps` | Resting blood pressure (mm Hg) | numeric |
| `chol` | Serum cholesterol (mg/dl) | numeric |
| `fbs` | Fasting blood sugar above 120 mg/dl | binary |
| `restecg` | Resting ECG result (0 to 2) | nominal |
| `thalach` | Maximum heart rate achieved | numeric |
| `exang` | Exercise-induced angina | binary |
| `oldpeak` | ST depression induced by exercise | numeric |
| `slope` | Slope of the peak exercise ST segment (1 to 3) | nominal |
| `ca` | Major vessels coloured by fluoroscopy (0 to 3) | ordinal count |
| `thal` | Thalassemia (3, 6, 7) | nominal |

---

## 3. Architecture

```mermaid
flowchart LR
    subgraph Data and experimentation
        UCI[(UCI dataset)] --> DL[download_heart_disease.py]
        DL --> EDA[preprocess_and_eda.py<br/>cleaning, EDA figures]
        EDA --> PREP[prepare_features.py]
        PREP --> TUNE[tune_and_select_models.py<br/>nested CV, grid search]
        TUNE --> FINAL[train_final_model.py<br/>full pipeline]
        TUNE -. runs .-> MLF[(MLflow<br/>tracking and registry)]
        FINAL -. logs model .-> MLF
    end

    subgraph Delivery
        FINAL --> ART[(models/final/<br/>pipeline.joblib + metadata)]
        ART --> IMG[Docker image<br/>heart-disease-api]
    end

    subgraph Runtime on Kubernetes
        IMG --> POD1[API pod 1]
        IMG --> POD2[API pod 2]
        SVC[Service LB / Ingress] --> POD1
        SVC --> POD2
        CLIENT([Client]) -->|POST /predict| SVC
        POD1 -->|/metrics| PROM[(Prometheus)]
        POD2 -->|/metrics| PROM
        PROM --> GRAF[Grafana dashboard]
        POD1 -->|JSON logs| LOGS[(stdout / log store)]
        POD2 -->|JSON logs| LOGS
    end

    subgraph CI on GitHub Actions
        GH[push or PR] --> LINT[lint: ruff]
        LINT --> TEST[unit tests: pytest]
        TEST --> TRAIN[train: full pipeline run]
        TRAIN -. artifacts .-> ARTS[(run artifacts<br/>logs, models, reports)]
    end
```

| Component | Technology | Responsibility |
|---|---|---|
| Data and modelling | Python 3.11, pandas, scikit-learn 1.5 | Cleaning, EDA, models, tuning |
| Experiment tracking | MLflow 2.17 (SQLite backend) | Parameters, metrics, plots, models, registry |
| Serving | FastAPI, Pydantic, Uvicorn | JSON validation, `/predict`, `/health`, `/metrics` |
| Packaging | Docker (python:3.11-slim, non-root) | Reproducible runtime |
| Orchestration | Kubernetes (Docker Desktop or Minikube) | 2 replicas, probes, rolling updates |
| Observability | Structured JSON logs, Prometheus, Grafana | Request logs, metrics, dashboard |
| CI | GitHub Actions | Lint, tests, training, artifacts |
| Testing | pytest, pytest-cov | Unit and API tests |

---

## 4. Setup and installation

The steps below assume Windows, PowerShell, Python 3.11 and Docker Desktop. Each step's outputs feed the next.

### 4.1 Clone and create the environment

```powershell
git clone <REPO_URL>
cd Heart_Disease_Prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

The pinned versions in `requirements.txt` include `numpy==1.26.4`. NumPy is kept below 2.0 because several compiled packages were built against NumPy 1.x, and mixing versions causes the import error recorded during development.

### 4.2 Run the pipeline

```powershell
python download_heart_disease.py        # fetches the dataset into data\heart_disease\
python preprocess_and_eda.py            # cleaning and EDA figures in reports\figures\
python prepare_features.py              # stratified split, encoding and scaling
python tune_and_select_models.py        # nested CV, grid search, model selection (several minutes)
python train_final_model.py             # full pipeline saved to models\final\
python verify_reproducibility.py        # checks that the saved model reproduces its results
python track_experiments.py             # logs every run to MLflow (optional, several minutes)
```

### 4.3 Run the tests and linter

```powershell
ruff check .
pytest --cov=heart_pipeline --cov=train_final_model --cov=predict
```

### 4.4 Serve the model

```powershell
docker build -t heart-disease-api:1.0.0 .
docker run --rm -p 8000:8000 heart-disease-api:1.0.0
curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "@sample_request.json"
```

### 4.5 Deploy to local Kubernetes

Enable Kubernetes in Docker Desktop, then:

```powershell
.\scripts\deploy_local.ps1
python scripts\verify_endpoints.py --base-url http://localhost
```

### 4.6 Monitoring stack

```powershell
docker compose -f docker-compose.monitoring.yml up --build
```

Grafana runs at http://localhost:3000, Prometheus at http://localhost:9090, and the API at http://localhost:8000.

### 4.7 Viewing MLflow

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://127.0.0.1:5000.

---

## 5. Exploratory data analysis

EDA is implemented in `preprocess_and_eda.py`, and the figures are written to `reports/figures/`.

| Figure | Content | Purpose |
|---|---|---|
| `01_class_balance.png` | Patients per class, with percentages | Checks whether the classes are balanced, and motivates `class_weight="balanced"` |
| `02_numeric_histograms.png` | Distributions of six numeric features, split by diagnosis | Shape, skew and separation of each feature |
| `03_numeric_boxplots.png` | The same features as boxplots | Outliers and median differences |
| `04_categorical_counts.png` | Seven categorical features split by diagnosis | Association between each category and disease |
| `05_target_correlations.png` | Correlation of each feature with disease | Ranking of individual associations |
| `06_correlation_heatmap.png` | Correlation matrix of model features | Redundancy between features |

### 5.1 Findings

Summarise the findings from your figures here. Points to check:

- **Class balance (Figure 01):** TBD, with the disease percentage.
- **Numeric features (Figures 02 and 03):** which features separate the two classes most clearly, for example `thalach` and `oldpeak` are typically strong. Confirm from your plots.
- **Categorical features (Figure 04):** which categories show the largest difference in disease rate.
- **Correlations (Figures 05 and 06):** the strongest associations with the target, and any pairs of features that are highly correlated.

### 5.2 Cleaning decisions

- **Missing values.** The exploratory script drops the 6 incomplete rows, which is 2% of the data. The final training pipeline is different: it imputes instead (median for numeric features, most frequent for categorical features), so every patient is used. The imputers are fitted on training data only.
- **Target.** `num` is collapsed to a binary label, because the number of patients per severity level is small. The original severity levels are not modelled.
- **Duplicates.** Duplicate rows are removed, if any.

---

## 6. Feature engineering and preprocessing

The preprocessing is one sklearn `Pipeline` in `heart_pipeline.py`, so the same steps run in training, evaluation, and prediction.

| Feature group | Steps | Reason |
|---|---|---|
| Nominal (`cp`, `restecg`, `slope`, `thal`) | Most-frequent imputation, one-hot encoding (first level dropped) | Unordered categories. Dropping one level avoids collinearity. |
| Numeric (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`) | Median imputation, standardisation | Puts features on a common scale for the linear model. `ca` is an ordinal count and is scaled as numeric. |
| Binary (`sex`, `fbs`, `exang`) | Most-frequent imputation, passthrough | Already 0 or 1 |

**Leakage control.** The split is made first. Every transformer is fitted on the training split only. A unit test checks that the scaler's mean matches the training data rather than the full dataset. Logistic regression is also scaled inside each cross-validation fold.

**Unseen categories.** At prediction time, a category never seen in training is encoded as all zeros, so the API does not fail on unexpected values.

---

## 7. Modelling

### 7.1 Candidate models

| Model | Configuration | Rationale |
|---|---|---|
| Logistic regression | Standard scaling, `class_weight="balanced"`, regularisation `C` in {0.01, 0.1, 1, 10} | Interpretable linear baseline |
| Random forest | `class_weight="balanced"`, `n_estimators` in {200, 500}, `max_depth` in {None, 4, 8}, `min_samples_leaf` in {1, 2, 4}, `max_features` in {sqrt, log2} | Non-linear model that captures feature interactions. 36 configurations. |

Both models use `class_weight="balanced"`, which weights the minority class more heavily during training.

### 7.2 Evaluation design

- **Nested cross-validation.** An outer 5-fold stratified loop estimates generalisation. Inside each outer training fold, an inner 5-fold grid search chooses the hyperparameters. This avoids the optimistic bias that comes from tuning and scoring on the same data.
- **Primary metric: ROC-AUC.** It measures how well the model ranks patients by risk, independent of any decision threshold. The other metrics are reported for context.
- **Secondary metrics.** Accuracy, precision, recall and F1 at the default 0.5 threshold. Recall (sensitivity) matters most in screening, because a missed case is usually the costliest error. Precision measures how many flagged patients truly have disease.
- **Held-out test set.** 20% of patients, stratified, were kept aside. The test set was scored once, after all decisions were made.

### 7.3 Model selection

The model with the highest mean nested-CV ROC-AUC is selected. `tune_and_select_models.py` writes the reasoning to `reports/model_selection_report.md`. If two models differ by less than the fold-to-fold variation, the report says so, and the choice is then based on simplicity and interpretability.

### 7.4 Final model

The selected classifier is re-created with its tuned hyperparameters and placed into the full preprocessing pipeline. It is trained on the training split, which uses all 303 patients through imputation. The saved artifact accepts raw patient records, so no separate cleaning step is needed at prediction time.

---

## 8. Experiment tracking

MLflow tracks every experiment in `track_experiments.py`, under the experiment name `heart-disease-classification`. The SQLite backend is stored in `mlflow.db`.

| Run type | Name | Contents |
|---|---|---|
| Model family | `tuning_<model>` | Search space and CV settings (parameters). Nested-CV metrics per outer fold (with step), mean and standard deviation. Best hyperparameters, test metrics, confusion counts, ROC and confusion-matrix plots, the fitted model. |
| Configuration (nested child) | `cfg_NNN` | One run per hyperparameter configuration (40 in total), with its parameters and 5-fold CV metrics. |
| Baseline | `baseline_<model>` | The untuned models, for comparison with the tuned versions. |
| Summary | `model_selection_summary` | Nested-CV and test comparison plots, the selection decision, the report and figures. |

The selected model is registered as `heart-disease-classifier` in the MLflow Model Registry. A separate experiment, `heart-disease-final`, records the final pipeline with its metadata, its test metrics and its pinned requirements.

### 8.1 Results summary

Copy the values from `reports/nested_cv_results.csv`, `reports/test_results.csv`, and `models/final/metadata.json`.

**Nested cross-validation (mean ± standard deviation over 5 outer folds)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | TBD | TBD | TBD | TBD | TBD |
| Random forest | TBD | TBD | TBD | TBD | TBD |

**Held-out test set (61 patients)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression (tuned) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Random forest (tuned) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Final pipeline (selected model) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

**Selected hyperparameters:** TBD (from the "Final tuned models" section of `reports/model_selection_report.md`).

**Interpretation.** Discuss in your own words: which model won and by how much, whether the gap exceeds the fold-to-fold standard deviation, the recall-precision trade-off at the 0.5 threshold, and which features the random forest relies on (`reports/figures/09_random_forest_feature_importance.png`).

### 8.2 Tracking screenshots

- MLflow experiment list and the run table (Section 14, items 7 and 8)
- The `tuning_random_forest` run, with its metrics and parameters
- The nested-CV comparison plot logged in `model_selection_summary`

---

## 9. Serving API

The API is in `serving/app.py`. Requests and responses are validated with Pydantic, and the model is loaded once at startup.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Accepts one patient record as JSON. Returns `prediction` (0 or 1), `label`, `confidence` (probability of the predicted class), `probability_disease`, `threshold` and `model_version`. |
| `GET /health` | Liveness and model status. Used by the Kubernetes probes. |
| `GET /metrics` | Prometheus metrics. |
| `GET /docs` | Interactive Swagger UI. |

**Validation.** Categorical fields accept only the UCI codes, numeric fields are range-checked, and unknown fields are rejected with HTTP 422. `ca` and `thal` may be null, in which case they are imputed.

**Errors.** A missing model stops the service at startup with a clear message. An inference failure returns HTTP 500 and increments an error counter.

### 9.1 Logging

Each request writes an `http_request` JSON event, and each prediction writes a `prediction` event. Both carry the same `request_id`, which the client can supply in the `X-Request-ID` header. **Patient features are never logged.** Only the outcome, the probability and the request ID are recorded.

### 9.2 Metrics and monitoring

Seven metrics are exposed: request count by route and status, latency histogram, in-flight requests, predictions by outcome, the probability histogram, inference errors, and model status. Prometheus scrapes `/metrics` every 5 seconds, and a Grafana dashboard with twelve panels shows traffic, errors, latency percentiles, outcomes and model status.

### 9.3 Monitoring screenshots

- Prometheus targets page showing the API as UP
- Grafana dashboard with data (Section 14, item 10)
- A log excerpt showing a matching `http_request` and `prediction` pair

---

## 10. CI/CD and deployment

### 10.1 Continuous integration

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs on every push and pull request. Training runs after lint and tests pass.

```mermaid
flowchart LR
    PUSH[push / pull request] --> LINT[Lint<br/>ruff check]
    LINT --> UT[Unit tests<br/>pytest + coverage]
    UT --> TRAIN[Train<br/>download, EDA, tune,<br/>train, verify, smoke test]
    TRAIN --> SUM[Job summary<br/>test metrics, data hash]
    LINT -. logs .-> ART1[(lint logs)]
    UT -. JUnit, coverage, logs .-> ART2[(test reports)]
    TRAIN -. models, reports, mlflow.db, logs .-> ART3[(training artifacts)]
```

| Job | Trigger | Output |
|---|---|---|
| Lint | Every push and PR | `ruff check` log |
| Unit tests | Every push and PR | JUnit XML, coverage XML, pytest log, test summary on the run page |
| Train | Push to `main` or `master`, or a manual run | The full pipeline run; metrics and data hash on the run page; models, reports and logs as artifacts |

Each run uploads its artifacts with the run ID in the name, kept for 30 days. The run page shows the final model's test metrics.

### 10.2 Continuous deployment

Deployment is a local, scripted step. `scripts/deploy_local.ps1` builds the image, applies the Kubernetes manifests, waits for the rollout, and runs `scripts/verify_endpoints.py`. The CI pipeline does not yet build and publish the image or deploy it automatically (see Section 12).

### 10.3 Kubernetes deployment

`k8s/deployment.yaml` defines:

- A Deployment with **2 replicas**, a rolling update with `maxUnavailable: 0`, and `/health` readiness and liveness probes. Traffic reaches a pod only after its model has loaded.
- A non-root user, a read-only root filesystem, dropped Linux capabilities, and a RuntimeDefault seccomp profile.
- Resource requests and limits (100m / 256Mi requests, 500m / 512Mi limits).
- A ClusterIP Service for the Ingress (`k8s/ingress.yaml`, optional) and a LoadBalancer Service on localhost:80.

### 10.4 Deployment verification

`scripts/verify_endpoints.py` checks: health and model status, a valid prediction and its format, a confidence between 0.5 and 1.0, repeatability, a 422 response for invalid input, and the docs page. The results are written to `logs/verify_*.log`.

### 10.5 Deployment and CI screenshots

- GitHub Actions run summary with all three jobs green
- The lint log and test summary
- The training job summary with metrics
- `kubectl get pods` with both pods `1/1 Running`
- `kubectl rollout status` completing successfully
- `verify_endpoints.py` output with all checks passing
- A successful request in Swagger UI (`/docs`)

---

## 11. Reproducibility

Reproducibility is designed in at four levels:

1. **Pinned dependencies.** `requirements.txt` and `requirements-serve.txt` pin every package. The Docker image installs the same serving versions, so the pickled pipeline loads with the versions it was trained with.
2. **Fixed seeds and deterministic splits.** `RANDOM_STATE = 42` is used everywhere. A unit test checks that the split and the training output are identical on repeated runs.
3. **Data fingerprinting.** `metadata.json` records the SHA-256 hash of the raw data file, the split settings, the hyperparameters and the library versions.
4. **Reproducibility check.** `verify_reproducibility.py` checks the data hash, reloads the saved pipeline, and retrains from scratch. It fails if the predictions differ by more than 1e-9.

---

## 12. Limitations and future work

**Limitations**

- **Small dataset.** About 300 patients from one site. Confidence intervals are wide, and the fold-to-fold standard deviations show it.
- **Two cleaning paths.** The tuning step uses the 297 complete rows, while the final pipeline uses all 303 patients through imputation. The results are therefore close but not identical. A single shared preprocessing path would remove this difference.
- **Single threshold.** Predictions use 0.5. A deployment threshold should be chosen from the clinical cost of false negatives and false positives.
- **Calibration not assessed.** ROC-AUC measures ranking, not whether a predicted probability is accurate.
- **No external validation.** The model has not been tested on other populations or hospitals.
- **Not a clinical tool.** It is an academic exercise and must not inform medical decisions.

**Future work**

- Publish the Docker image to a registry from CI, and deploy to a managed cluster (GKE, EKS or AKS).
- Add Prometheus alert rules and ship logs to a central store.
- Add calibration analysis and threshold selection based on cost.
- Track data drift on the input features and on the predicted probabilities over time.

---

## 13. Repository structure

```
Heart_Disease_Prediction/
├── download_heart_disease.py      # data acquisition
├── preprocess_and_eda.py          # cleaning and EDA figures
├── prepare_features.py            # split, encode, scale
├── heart_pipeline.py              # shared preprocessing pipeline and schema
├── tune_and_select_models.py      # nested CV, tuning, selection
├── train_models.py                # baseline models
├── train_final_model.py           # final pipeline and saved artifacts
├── track_experiments.py           # MLflow logging
├── verify_reproducibility.py      # reproducibility checks
├── predict.py                     # batch prediction from CSV
├── serving/
│   ├── app.py                     # FastAPI service
│   └── observability.py           # JSON logging and Prometheus metrics
├── tests/                         # pytest unit and API tests
├── k8s/                           # Kubernetes manifests
├── monitoring/                    # Prometheus and Grafana configuration
├── scripts/                       # deployment, verification, traffic
├── docs/                          # deployment, monitoring and this report
├── .github/workflows/ci.yml       # CI pipeline
├── Dockerfile
├── docker-compose.monitoring.yml
├── requirements.txt
├── requirements-serve.txt
└── requirements-dev.txt
```

---

## 14. Figures and screenshots

Replace each placeholder with the screenshot. The items are listed in the order they appear in the report.

| # | Item | Section | Status |
|---|---|---|---|
| 1 | Architecture diagram (rendered Mermaid) | 3 | Included above |
| 2 | Data and EDA figure 01, class balance | 5 | Generated by `preprocess_and_eda.py` |
| 3 | EDA figure 02, numeric histograms | 5 | Generated |
| 4 | EDA figure 06, correlation heatmap | 5 | Generated |
| 5 | Model comparison: ROC curves | 8 | Generated by `train_models.py` |
| 6 | Model comparison: confusion matrices | 8 | Generated |
| 7 | MLflow experiment list | 8.2 | TBD |
| 8 | MLflow run for `tuning_random_forest` | 8.2 | TBD |
| 9 | Prometheus targets page | 9.3 | TBD |
| 10 | Grafana dashboard with data | 9.3 | TBD |
| 11 | GitHub Actions run summary (all jobs green) | 10.1 | TBD |
| 12 | GitHub Actions training job summary | 10.1 | TBD |
| 13 | `kubectl get pods` and rollout status | 10.5 | TBD |
| 14 | `verify_endpoints.py` output | 10.5 | TBD |
| 15 | Swagger UI, successful prediction | 9 | TBD |

**Example placeholder for an image:**

```markdown
![Figure 11: GitHub Actions run summary](images/fig11_ci_summary.png)
```

Store screenshots in `docs/images/` and keep their names consistent with the table.

---

## 15. References

1. Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Schmid, J. J., Sandhu, S., Guppy, K. H., Lee, S., & Froelicher, V. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304–310.
2. UCI Machine Learning Repository. Heart Disease Data Set. https://archive.ics.uci.edu/dataset/45/heart+disease
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
4. MLflow documentation. https://mlflow.org/docs/latest/
5. FastAPI documentation. https://fastapi.tiangolo.com/
6. Prometheus documentation. https://prometheus.io/docs/
7. Kubernetes documentation. https://kubernetes.io/docs/

---

## Appendix: converting this report to PDF

GitHub renders this Markdown, including the Mermaid diagrams, so the repository page is a good preview. To produce a PDF:

- **VS Code:** install the "Markdown PDF" extension, open this file and run *Markdown PDF: Export (pdf)*.
- **Pandoc** (with a LaTeX engine installed): `pandoc docs/PROJECT_REPORT.md -o PROJECT_REPORT.pdf --toc`. Mermaid blocks need the `mermaid-filter` or should be exported as images first.
- **Browser:** open the rendered file on GitHub and use *Print → Save as PDF*.
