"""Shared data cleaning for the ML track (notebooks 04, 05, 06).

Everything here is wrapped in ONE scikit-learn Pipeline, so in cross-validation it is
learned from the training folds only and then applied unchanged to the test fold and
to the test areas. That is what prevents leakage.

Steps, in order:
1. PercentileClipper  - extreme values are cut to the 1st / 99th percentile of the
                        TRAINING data (one bad pixel can't stretch the scale).
2. SimpleImputer      - missing values (pixels cloudy all season) are filled with the
                        training median, and an extra 0/1 column "was missing" is added,
                        so the model can still learn that the value was missing.
3. StandardScaler     - every clue is put on the same scale (mean 0, spread 1). Needed
                        by logistic regression and SVM; harmless for tree models.

Columns that must NEVER be features: area, block_id, fold, x, y, label, sample_type
(they would tell the model WHERE a pixel is or give away the answer).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config

NOT_FEATURES = ["area", "block_id", "fold", "x", "y", "label", "sample_type"]


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Cuts each column to [low, high] percentiles learned in fit(). NaN stays NaN."""

    def __init__(self, low: float = 1.0, high: float = 99.0):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X, self.low, axis=0)
        self.hi_ = np.nanpercentile(X, self.high, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lo_, self.hi_)          # np.clip keeps NaN as NaN

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [], dtype=object)


def make_preprocessor(scale: bool = True) -> Pipeline:
    """The cleaning steps as one pipeline: clip -> impute (+ missing flags) -> scale."""
    steps = [
        ("clip", PercentileClipper(1.0, 99.0)),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def drop_excluded_labels(df: pd.DataFrame, exclusions=None, verbose: bool = True) -> pd.DataFrame:
    """Removes pixels that lie inside a wrong label outline (src/label_exclusions.json).

    The same file is used for the tiles (dataset.py, metrics.load_area), so the ML
    and U-Net tracks ignore exactly the same land."""
    from matplotlib.path import Path
    from src.dataset import load_exclusions
    exclusions = load_exclusions() if exclusions is None else exclusions
    if not exclusions or df.empty:
        return df
    xy = df[["x", "y"]].to_numpy(dtype=float)
    inside = np.zeros(len(df), dtype=bool)
    for e in exclusions:
        hit = Path(np.asarray(e["ring"], dtype=float)).contains_points(xy)
        if "area" in e:
            hit &= (df["area"] == e["area"]).to_numpy()
        if verbose and hit.any():
            print(f"[labels] ignoring {hit.sum()} pixels inside '{e['name']}'")
        inside |= hit
    return df[~inside].reset_index(drop=True)


def load_pixels(path: str | None = None, exclude_wrong_labels: bool = True) -> pd.DataFrame:
    """Reads pixels_2020.csv and RE-ASSIGNS the folds from src/block_folds.csv.

    The fold column stored on Drive may be from an older fold version, so it is
    always recomputed here: training rows get features.assign_folds(block_id),
    test rows get -1. Pixels inside a wrong label (src/label_exclusions.json) are
    dropped unless exclude_wrong_labels=False.
    """
    from src import features as F    # imported here so this module works without ee
    path = path or f"{config.CSV_DIR}/pixels_2020.csv"
    df = pd.read_csv(path)
    if exclude_wrong_labels:
        df = drop_excluded_labels(df)
    train = df["area"].isin(config.TRAIN_AREAS)
    df["fold"] = -1
    df.loc[train, "fold"] = F.assign_folds(df.loc[train, "block_id"].astype(np.int64))
    df["kind"] = df["sample_type"].map(config.SAMPLE_TYPES)
    return df


def feature_matrix(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """The model inputs only (never location, fold or answer columns)."""
    features = list(features or config.ALL_FEATURES)
    bad = set(features) & set(NOT_FEATURES)
    if bad:
        raise ValueError(f"These columns must never be features: {sorted(bad)}")
    return df[features]
