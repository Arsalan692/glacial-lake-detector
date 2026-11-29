"""The six ML models, their tuning ranges and scoring helpers (notebooks 05 and 06).

Owner: Ibad (ML track). Every model is a scikit-learn Pipeline:
    preprocess (clip -> impute + missing flags -> scale)  ->  classifier
so the cleaning is learned inside each cross-validation fold (no leakage).

Models
------
logreg  Logistic regression                 simple baseline (a straight-line rule)
otsu    Water-index threshold (Otsu)        the "old manual" baseline: MNDWI above a cut-off = water
rf      Random Forest                       many decision trees vote
xgb     XGBoost                             trees built one after another, each fixing the last one's mistakes
lgbm    LightGBM                            a faster version of the same idea
svm     SVM, RBF kernel (approximated)      Nystroem + linear SGD: the same curved boundary idea,
                                            but fast enough to predict millions of tile pixels on free Colab
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from src import config
from src.preprocess import make_preprocessor

MODEL_NAMES = ["logreg", "otsu", "rf", "xgb", "lgbm", "svm"]
TUNED = ["logreg", "rf", "xgb", "lgbm", "svm"]          # otsu has nothing to tune

# Groups of near-duplicate clues (EDA, notebook 04), used to read SHAP charts fairly
CLUE_GROUPS = {
    "visible (B2,B3,B4)": ["B2", "B3", "B4"],
    "near-infrared (B8)": ["B8"],
    "short-wave infrared (B11,B12)": ["B11", "B12"],
    "water indices (NDWI,MNDWI)": ["NDWI", "MNDWI"],
    "vegetation (NDVI)": ["NDVI"],
    "elevation": ["elevation"],
    "slope": ["slope"],
    "hillshade (shadow)": ["hillshade"],
    "radar (VV,VH)": ["VV", "VH"],
}


# ---------------------------------------------------------------------------
# The Otsu baseline: one cut-off on the water index, found automatically
# ---------------------------------------------------------------------------
def otsu_threshold(values, bins: int = 256) -> float:
    """Otsu's method: the cut-off that best splits a histogram into two groups."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    hist, edges = np.histogram(v, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])


class OtsuWaterIndex(BaseEstimator, ClassifierMixin):
    """Predicts lake where MNDWI is above an Otsu cut-off learned from the training data."""

    def __init__(self, feature: str = "MNDWI"):
        self.feature = feature

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.threshold_ = otsu_threshold(X[self.feature])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        x = pd.DataFrame(X)[self.feature].to_numpy(dtype=float)
        p = 1.0 / (1.0 + np.exp(-(x - self.threshold_) * 20.0))      # smooth step at the cut-off
        p = np.where(np.isfinite(p), p, 0.0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Model builders and tuning ranges (used with Optuna)
# ---------------------------------------------------------------------------
def _classifier(name: str, p: dict):
    seed = config.SEED
    if name == "logreg":
        return LogisticRegression(C=p.get("C", 1.0), max_iter=3000)
    if name == "rf":
        return RandomForestClassifier(n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth"),
                                      min_samples_leaf=p.get("min_samples_leaf", 1),
                                      max_features=p.get("max_features", "sqrt"), n_jobs=-1, random_state=seed)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.1),
                             max_depth=p.get("max_depth", 6), subsample=p.get("subsample", 1.0),
                             colsample_bytree=p.get("colsample_bytree", 1.0),
                             min_child_weight=p.get("min_child_weight", 1), tree_method="hist",
                             n_jobs=-1, random_state=seed, eval_metric="logloss")
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.1),
                              num_leaves=p.get("num_leaves", 31), subsample=p.get("subsample", 1.0), subsample_freq=1,
                              colsample_bytree=p.get("colsample_bytree", 1.0),
                              min_child_samples=p.get("min_child_samples", 20), n_jobs=-1,
                              random_state=seed, verbose=-1)
    if name == "svm":
        return Pipeline([("rbf", Nystroem(kernel="rbf", gamma=p.get("gamma", 0.1), n_components=500, random_state=seed)),
                         ("sgd", SGDClassifier(loss="log_loss", alpha=p.get("alpha", 1e-4), max_iter=2000,
                                               random_state=seed))])
    raise ValueError(name)


def build(name: str, params: dict | None = None) -> Pipeline:
    """A complete model: cleaning + classifier (otsu works on the raw water index)."""
    params = params or {}
    if name == "otsu":
        return Pipeline([("otsu", OtsuWaterIndex())])
    return Pipeline([("prep", make_preprocessor()), ("model", _classifier(name, params))])


def suggest(name: str, trial) -> dict:
    """The search ranges Optuna explores for each model (IMPLEMENTATION_PLAN.md 5.4)."""
    if name == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 100, log=True)}
    if name == "rf":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", 5, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5])}
    if name == "xgb":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10)}
    if name == "lgbm":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True)}
    if name == "svm":
        return {"gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
                "alpha": trial.suggest_float("alpha", 1e-6, 1e-2, log=True)}
    return {}


# ---------------------------------------------------------------------------
# Cross-validation on whole blocks (never random pixels)
# ---------------------------------------------------------------------------
def block_cv(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, folds: np.ndarray,
             keep_models: bool = False):
    """Train on 4 folds, test on the 5th, for every fold. Returns a per-fold table
    (and the 5 fitted models if keep_models). Scores at the 0.5 cut-off are for
    RANKING models only: the pixel table is 50/50 by design, not like real land."""
    rows, fitted = [], {}
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        m = build(name, params).fit(X[tr], y[tr])
        pred = m.predict(X[te])
        rows.append({"model": name, "fold": int(k), "n_test": int(te.sum()),
                     "f1": f1_score(y[te], pred), "precision": precision_score(y[te], pred, zero_division=0),
                     "recall": recall_score(y[te], pred)})
        if keep_models:
            fitted[int(k)] = m
    table = pd.DataFrame(rows)
    return (table, fitted) if keep_models else table


# ---------------------------------------------------------------------------
# First transfer result from the pixel table (no tiles needed)
# ---------------------------------------------------------------------------
def transfer_rates(model, df_area: pd.DataFrame, features: list[str]) -> dict:
    """On one test area's sampled pixels: share of lake pixels found (recall), and share
    of each look-alike kind wrongly called lake (false-alarm rate per kind).

    These are fair because pixels of each kind were sampled at random WITHIN that kind.
    Precision and F1 are NOT computed here: they depend on how common lakes really are,
    which the 50/50 table does not show (they come from the tiles in notebook 08)."""
    pred = model.predict(df_area[features])
    out = {"lake recall": float(pred[df_area.label.to_numpy() == 1].mean())}
    for kind in ["shadow", "ice_snow", "river", "other"]:
        m = (df_area.kind == kind).to_numpy()
        out[f"false alarms: {kind}"] = float(pred[m].mean()) if m.any() else np.nan
    return out
