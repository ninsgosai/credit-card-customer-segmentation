"""Load the credit-card table and fit preprocessing on the training split only.

The raw CSV stays in the user cache. CUST_ID is kept for traceability and is
not a model feature. Outliers are flagged with the training-set IQR fences and
are not deleted.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_PATH = Path.home() / ".cache" / "cc_clustering" / "CC_GENERAL.csv"
DATA_SOURCE = {
    "requested": "https://www.kaggle.com/datasets/arjunbhasin2013/ccdata",
    "kaggle_api": "https://www.kaggle.com/api/v1/datasets/download/arjunbhasin2013/ccdata",
    "kaggle_blocker": "No kaggle.json credentials, and the unauthenticated Kaggle API request timed out.",
    "file_used": "https://raw.githubusercontent.com/hamzagorgulu/Credit-Card-Dataset-Analysis/main/CC%20GENERAL.csv",
    "file_check": "8950 data rows and the 18 Kaggle column names, including CUST_ID.",
}

BASE_FEATURES = [
    "BALANCE",
    "BALANCE_FREQUENCY",
    "PURCHASES",
    "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES",
    "CASH_ADVANCE",
    "PURCHASES_FREQUENCY",
    "ONEOFF_PURCHASES_FREQUENCY",
    "PURCHASES_INSTALLMENTS_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY",
    "CASH_ADVANCE_TRX",
    "PURCHASES_TRX",
    "CREDIT_LIMIT",
    "PAYMENTS",
    "MINIMUM_PAYMENTS",
    "PRC_FULL_PAYMENT",
    "TENURE",
]
RATIO_FEATURES = [
    "PURCHASES_TO_LIMIT",
    "CASH_ADVANCE_TO_LIMIT",
    "PAYMENTS_TO_LIMIT",
    "BALANCE_TO_LIMIT",
]


def load_raw(path=CACHE_PATH):
    frame = pd.read_csv(path)
    expected = ["CUST_ID"] + BASE_FEATURES
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return frame.loc[:, expected].copy()


def inspect_raw(frame):
    duplicated_ids = int(frame["CUST_ID"].duplicated().sum())
    duplicated_rows = int(frame.duplicated().sum())
    missing = {column: int(frame[column].isna().sum()) for column in frame.columns}
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "duplicate_customer_ids": duplicated_ids,
        "duplicate_rows": duplicated_rows,
        "missing_values": missing,
    }


def split_frame(frame, seed, train_fraction):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame))
    cut = int(round(len(frame) * train_fraction))
    train_index = np.sort(order[:cut])
    eval_index = np.sort(order[cut:])
    return frame.iloc[train_index].copy(), frame.iloc[eval_index].copy(), train_index, eval_index


def _ratios(frame):
    limit = frame["CREDIT_LIMIT"].to_numpy(dtype=float)
    safe = np.where(limit > 0, limit, np.nan)
    out = pd.DataFrame(index=frame.index)
    out["PURCHASES_TO_LIMIT"] = frame["PURCHASES"] / safe
    out["CASH_ADVANCE_TO_LIMIT"] = frame["CASH_ADVANCE"] / safe
    out["PAYMENTS_TO_LIMIT"] = frame["PAYMENTS"] / safe
    out["BALANCE_TO_LIMIT"] = frame["BALANCE"] / safe
    return out.fillna(0.0)


def _iqr_fence(values):
    q1 = float(np.quantile(values, 0.25))
    q3 = float(np.quantile(values, 0.75))
    span = q3 - q1
    return q1 - 1.5 * span, q3 + 1.5 * span


class Preprocessor:
    """Median imputation, ratio features, and one scaler fitted on training rows."""

    def __init__(self, scaler):
        if scaler not in ("minmax", "standard"):
            raise ValueError(scaler)
        self.scaler = scaler
        self.medians_ = None
        self.feature_names_ = BASE_FEATURES + RATIO_FEATURES
        self.bounds_ = {}
        self.minimum_ = None
        self.maximum_ = None
        self.mean_ = None
        self.scale_ = None

    def _impute(self, frame):
        filled = frame.loc[:, BASE_FEATURES].copy()
        for column, median in self.medians_.items():
            filled[column] = filled[column].fillna(median)
        return pd.concat([filled, _ratios(filled)], axis=1).loc[:, self.feature_names_]

    def fit(self, train_frame):
        self.medians_ = {column: float(train_frame[column].median()) for column in BASE_FEATURES}
        designed = self._impute(train_frame)
        matrix = designed.to_numpy(dtype=float)
        for name, column in zip(self.feature_names_, matrix.T):
            self.bounds_[name] = _iqr_fence(column)
        if self.scaler == "minmax":
            self.minimum_ = matrix.min(axis=0)
            self.maximum_ = matrix.max(axis=0)
            span = self.maximum_ - self.minimum_
            self.maximum_ = np.where(span == 0, self.minimum_ + 1.0, self.maximum_)
        else:
            self.mean_ = matrix.mean(axis=0)
            self.scale_ = matrix.std(axis=0)
            self.scale_ = np.where(self.scale_ == 0, 1.0, self.scale_)
        return self

    def transform(self, frame):
        matrix = self._impute(frame).to_numpy(dtype=float)
        if self.scaler == "minmax":
            scaled = (matrix - self.minimum_) / (self.maximum_ - self.minimum_)
        else:
            scaled = (matrix - self.mean_) / self.scale_
        return scaled

    def inverse(self, scaled):
        if self.scaler == "minmax":
            return scaled * (self.maximum_ - self.minimum_) + self.minimum_
        return scaled * self.scale_ + self.mean_

    def outlier_mask(self, frame):
        matrix = self._impute(frame).to_numpy(dtype=float)
        flagged = np.zeros(len(frame), dtype=bool)
        counts = {}
        for index, name in enumerate(self.feature_names_):
            low, high = self.bounds_[name]
            outside = (matrix[:, index] < low) | (matrix[:, index] > high)
            counts[name] = int(outside.sum())
            flagged |= outside
        return flagged, counts

    def to_dict(self):
        return {
            "scaler": self.scaler,
            "medians": self.medians_,
            "feature_names": self.feature_names_,
            "bounds": {name: list(pair) for name, pair in self.bounds_.items()},
            "minimum": None if self.minimum_ is None else self.minimum_.tolist(),
            "maximum": None if self.maximum_ is None else self.maximum_.tolist(),
            "mean": None if self.mean_ is None else self.mean_.tolist(),
            "scale": None if self.scale_ is None else self.scale_.tolist(),
        }

    @classmethod
    def from_dict(cls, payload):
        model = cls(payload["scaler"])
        model.medians_ = payload["medians"]
        model.feature_names_ = payload["feature_names"]
        model.bounds_ = {name: tuple(pair) for name, pair in payload["bounds"].items()}
        model.minimum_ = None if payload["minimum"] is None else np.asarray(payload["minimum"], dtype=float)
        model.maximum_ = None if payload["maximum"] is None else np.asarray(payload["maximum"], dtype=float)
        model.mean_ = None if payload["mean"] is None else np.asarray(payload["mean"], dtype=float)
        model.scale_ = None if payload["scale"] is None else np.asarray(payload["scale"], dtype=float)
        return model


def save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
