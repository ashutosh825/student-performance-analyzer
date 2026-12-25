"""Shared, reproducible model logic for training, evaluation, and inference."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_data.csv"
MODEL_PATH = ROOT / "models" / "student_performance_model.pkl"
FEATURES = ["study_hours", "attendance", "previous_score", "assignments_completed", "sleep_hours"]
TARGET = "final_score"
BOUNDS = [(0.5, 10), (50, 100), (35, 95), (30, 100), (4, 9)]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    required = FEATURES + [TARGET]
    if set(df.columns) != set(required) or len(df) < 10:
        raise ValueError("Expected five features and final_score, with at least 10 records.")
    df = df[required].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Dataset contains missing or non-finite values.")
    for name, (lo, hi) in zip(FEATURES + [TARGET], BOUNDS + [(0, 100)]):
        if not df[name].between(lo, hi).all():
            raise ValueError(f"Out-of-range data in {name}")
    return df


def train(data=None):
    """Train models on the same fixed 80/20 split and return forest + metrics."""
    df = load_data() if data is None else data
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.20, random_state=42
    )
    candidates = {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42),
    }
    metrics = {}
    for name, estimator in candidates.items():
        estimator.fit(x_train, y_train)
        prediction = estimator.predict(x_test)
        metrics[name] = {
            "mae": float(mean_absolute_error(y_test, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, prediction))),
            "r2": float(r2_score(y_test, prediction)),
        }
    return candidates["random_forest"], {
        "dataset": "synthetic",
        "train_samples": len(x_train),
        "test_samples": len(x_test),
        "random_state": 42,
        "models": metrics,
    }


def categorize(score):
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Average"
    return "Needs Improvement"


def predict(model, values):
    """Validate a single observation and keep feature names/order consistent."""
    if len(values) != len(FEATURES):
        raise ValueError("Exactly five features are required.")
    inputs = [float(v) for v in values]
    for name, val, (lo, hi) in zip(FEATURES, inputs, BOUNDS):
        if not np.isfinite(val) or not lo <= val <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}.")
    sample = pd.DataFrame([inputs], columns=FEATURES)
    score = float(np.clip(model.predict(sample)[0], 0, 100))
    return score, categorize(score)
