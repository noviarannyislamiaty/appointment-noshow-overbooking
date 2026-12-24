"""Calibrated no-show probability models and evaluation metrics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .data import AGE_BANDS, FEATURE_COLUMNS, VISIT_TYPES, WEEKDAYS

NUMERIC = ["lead_time_days", "hour", "prior_noshows", "prior_visits", "reminder_sent", "distance_km"]
CATEGORICAL = ["weekday", "visit_type", "age_band"]
ENGINEERED = ["lead_log", "noshow_rate", "rem_x_lead", "rem_x_long_lead", "rem_x_prior"]


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Check required columns and allowed categories; return a clean copy."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    out = df[FEATURE_COLUMNS].copy()
    for col, allowed in (("weekday", WEEKDAYS), ("visit_type", VISIT_TYPES), ("age_band", AGE_BANDS)):
        bad = set(out[col].astype(str)) - set(allowed)
        if bad:
            raise ValueError(f"unknown {col} values: {sorted(bad)}")
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="raise").astype(float)
        if (out[col] < 0).any():
            raise ValueError(f"{col} must be non-negative")
    if not out["reminder_sent"].isin([0, 1]).all():
        raise ValueError("reminder_sent must be 0 or 1")
    out["lead_log"] = np.log1p(out["lead_time_days"])
    out["noshow_rate"] = out["prior_noshows"] / np.maximum(out["prior_visits"], 1)
    # reminder interactions let a linear model learn heterogeneous reminder effects (uplift)
    out["rem_x_lead"] = out["reminder_sent"] * out["lead_log"]
    out["rem_x_long_lead"] = out["reminder_sent"] * (out["lead_time_days"] > 14)
    out["rem_x_prior"] = out["reminder_sent"] * np.minimum(out["prior_noshows"], 3)
    return out


def _preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC + ENGINEERED),
        ("cat", OneHotEncoder(categories=[WEEKDAYS, VISIT_TYPES, AGE_BANDS], handle_unknown="ignore"), CATEGORICAL),
    ])


def make_logistic() -> Pipeline:
    return Pipeline([("pre", _preprocessor()), ("clf", LogisticRegression(max_iter=2000))])


def make_gbm_calibrated(seed: int = 0) -> CalibratedClassifierCV:
    base = Pipeline([("pre", _preprocessor()), ("clf", HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.0, random_state=seed))])
    return CalibratedClassifierCV(base, method="isotonic", cv=3)


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        raise ValueError("empty input")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def evaluate(y, p, n_bins: int = 10) -> dict:
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    base_rate = float(y.mean())
    return {
        "n": int(len(y)),
        "base_rate": base_rate,
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "brier_baseline_constant": float(brier_score_loss(y, np.full(len(y), base_rate))),
        "log_loss": float(log_loss(y, p)),
        "ece": expected_calibration_error(y, p, n_bins),
        "calibration_curve": {"mean_predicted": mean_pred.tolist(), "observed_rate": frac_pos.tolist()},
    }


def temporal_split(df: pd.DataFrame, valid_frac: float = 0.15, test_frac: float = 0.25):
    """Split by date so that validation and test sessions come after training ones."""
    dates = np.array(sorted(df["date"].unique()))
    n = len(dates)
    n_test = max(1, int(round(n * test_frac)))
    n_valid = max(1, int(round(n * valid_frac)))
    if n_test + n_valid >= n:
        raise ValueError("not enough dates to split")
    test_d = set(dates[n - n_test:])
    valid_d = set(dates[n - n_test - n_valid:n - n_test])
    is_test = df["date"].isin(test_d)
    is_valid = df["date"].isin(valid_d)
    return df[~is_test & ~is_valid].copy(), df[is_valid].copy(), df[is_test].copy()


@dataclass
class NoShowModel:
    """Wraps a fitted sklearn estimator plus model-selection metadata."""
    estimator: object
    name: str
    selection: dict = field(default_factory=dict)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = validate_features(df)
        with threadpool_limits(1):  # avoid OpenMP oversubscription on shared machines
            return self.estimator.predict_proba(X)[:, 1]

    def uplift(self, df: pd.DataFrame) -> np.ndarray:
        """S-learner uplift: predicted reduction in no-show probability from a reminder."""
        d0 = df.copy()
        d0["reminder_sent"] = 0
        d1 = df.copy()
        d1["reminder_sent"] = 1
        return self.predict_proba(d0) - self.predict_proba(d1)


def train_and_select(train: pd.DataFrame, valid: pd.DataFrame, seed: int = 0) -> tuple[NoShowModel, dict]:
    """Fit candidates on train, choose by validation Brier score, refit winner on train+valid."""
    with threadpool_limits(1):
        return _train_and_select(train, valid, seed)


def _train_and_select(train, valid, seed):
    candidates = {"logistic_regression": make_logistic, "gbm_isotonic": lambda: make_gbm_calibrated(seed)}
    Xtr, ytr = validate_features(train), train["no_show"].to_numpy()
    Xva, yva = validate_features(valid), valid["no_show"].to_numpy()
    scores = {}
    for name, factory in candidates.items():
        est = factory().fit(Xtr, ytr)
        p = est.predict_proba(Xva)[:, 1]
        scores[name] = {"valid_brier": float(brier_score_loss(yva, p)), "valid_auc": float(roc_auc_score(yva, p))}
    best = min(scores, key=lambda k: scores[k]["valid_brier"])
    full = pd.concat([train, valid])
    est = candidates[best]().fit(validate_features(full), full["no_show"].to_numpy())
    return NoShowModel(est, best, scores), scores


def fit_logistic(df: pd.DataFrame) -> NoShowModel:
    est = make_logistic().fit(validate_features(df), df["no_show"].to_numpy())
    return NoShowModel(est, "logistic_regression")
