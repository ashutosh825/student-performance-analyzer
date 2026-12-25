<div align="center">

# 🎓 Student Performance Analyzer

**An end-to-end supervised machine learning project that estimates a student's final examination score from five academic and lifestyle inputs.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B?logo=streamlit&logoColor=white)
[![Tests](https://github.com/ashutosh825/student-performance-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/ashutosh825/student-performance-analyzer/actions/workflows/tests.yml)

[Quick start](#quick-start) · [Architecture](#architecture) · [Evaluation](#model-evaluation) · [Project structure](#project-structure)

</div>

> **Educational demonstration:** The 1,000 records are synthetic, not real student data. The scores and categories are illustrative model estimates, not validated assessments of real students.

## Overview

The project implements the complete regression workflow: read and validate a dataset, split it into training and test sets, train a Random Forest, compare it against simpler baselines, evaluate held-out predictions, and expose the trained model through a Streamlit web interface.

- Five interactive input controls with validation and a predicted final score out of 100.
- Categorization using transparent score thresholds (not a separate classification model).
- Deterministic 80/20 split and reproducible training with a fixed random seed.
- Model serialization with Joblib; the app can also train from the bundled CSV on first use.
- Evaluation using MAE, RMSE, and R², with a mean and linear regression baseline.
- Automated regression tests, including inference and serialization.

## Architecture

```mermaid
flowchart LR
    A[Synthetic CSV] --> B[Validate and select features]
    B --> C[80/20 train-test split]
    C --> D[Train Random Forest and baselines]
    D --> E[Evaluate on held-out test set]
    D --> F[Save model via Joblib]
    G[Streamlit input form] --> H[Validate named features]
    H --> I[Random Forest inference]
    F --> I
    I --> J[Estimated score and category]
```

## Dataset

The bundled [CSV](data/student_data.csv) has 1,000 rows with no missing values. Its schema and supported ranges are:

| Field | Description | Range |
| --- | --- | --- |
| `study_hours` | Daily study time (hours) | 0.5–10 |
| `attendance` | Attendance (%) | 50–100 |
| `previous_score` | Prior examination score | 35–95 |
| `assignments_completed` | Assignment completion (%) | 30–100 |
| `sleep_hours` | Sleep per night (hours) | 4–9 |
| `final_score` | Target examination score | 0–100 (observed 26.7–100) |

No names, student IDs, or real academic records are included. The exact original data-generation script was not part of the source archive, so the bundled CSV is the reproducibility input.

## Model evaluation

The Random Forest uses 150 trees, a maximum depth of 10, and seed 42. Every model below was fitted on the same 800 training records and evaluated against the same 200 held-out synthetic records using Python 3.12 and the pinned dependencies.

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Mean prediction baseline | 10.79 | 13.12 | -0.004 |
| Linear regression | **4.33** | **5.31** | **0.836** |
| Random Forest Regressor | 4.85 | 5.91 | 0.796 |

- **MAE:** mean absolute prediction error, in score points.
- **RMSE:** penalizes larger errors more heavily, in score points.
- **R²:** fraction of target variation explained relative to a constant-mean benchmark.

The Random Forest improves upon the mean baseline, but linear regression performs better on this particular synthetic split. The app retains the original Random Forest implementation to demonstrate tree-based regression, deployment, and reproducible comparison rather than claiming it is the best model. See [metrics.json](metrics.json) for unrounded results and re-run training to reproduce them.

## Quick start

Use **Python 3.12**. Clone the repository and create an isolated Python environment.

```bash
git clone https://github.com/ashutosh825/student-performance-analyzer.git
cd student-performance-analyzer
python -m venv .venv
```

Activate it (Windows PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`), then:

```bash
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open the URL printed by Streamlit (normally `http://localhost:8501`). The model is regenerated locally instead of checking a large serialized model into Git. If training has not been run, the app trains the forest from the bundled data on first inference and caches it for the session.

Select fictional inputs, press **Predict performance**, and view the score and category. Categories are Excellent (≥85), Good (≥70), Average (≥50), or Needs Improvement (<50). They are simple thresholds applied to the estimated score.

## Project structure

```text
student-performance-analyzer/
├── app.py                 # Streamlit form and inference
├── model.py               # Validation, model training, prediction and scoring rules
├── train_model.py         # Reproducible experiment and model export
├── requirements.txt       # Pinned direct dependencies
├── metrics.json           # Reproduced evaluation results
├── data/
│   └── student_data.csv   # Original synthetic dataset
├── tests/
│   ├── test_model.py      # Model regression and validation tests
│   └── test_app.py        # Streamlit application smoke tests
├── .streamlit/config.toml  # UI theme
└── .github/workflows/tests.yml
```

The generated `models/student_performance_model.pkl` is ignored by Git. Joblib files can execute code when loaded; only load model artifacts you generated or from a trusted source.

## Testing

```bash
python -m unittest discover -v
```

Tests cover dataset validation, held-out metrics versus the mean baseline, feature order, input bounds, categories, Joblib serialization, and Streamlit inference. GitHub Actions runs the tests and the training command.

## Deployment

The repository is designed to work on Streamlit Community Cloud. Choose `app.py` as the entrypoint with Python 3.12; the pinned requirements and bundled synthetic CSV supply everything the app needs. No credentials, keys, databases, or real student information are required.

## Limitations and next steps

- Synthetic correlations may not generalize to real students, schools, exams, or changing cohorts.
- A single held-out split doesn't establish robustness; cross-validation and external validation are needed.
- A prediction is not causal, and categorical thresholds are illustrative. Do not use the app for consequential educational decisions.
- Future work: cross-validation, uncertainty estimates, and evaluating additional models on responsibly sourced, consented data.

## Author

**Ashutosh Kumar Singh** · [GitHub](https://github.com/ashutosh825)
