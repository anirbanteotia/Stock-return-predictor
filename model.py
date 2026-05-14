"""Model training and prediction.

Implements:
- A unified estimator wrapper supporting LightGBM and Ridge
- Walk-forward (expanding-window) cross validation suitable for time series
- Model persistence with joblib
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .features import feature_columns
from .utils import ensure_dir, get_logger

logger = get_logger(__name__)


# ---------- estimator wrapper ----------

@dataclass
class ReturnPredictor:
    """Unified model wrapper with feature scaling for linear models."""

    model_type: str = "lightgbm"
    params: Dict[str, Any] = field(default_factory=dict)
    feature_names_: List[str] = field(default_factory=list)
    scaler_: Any = None
    estimator_: Any = None

    def _make_estimator(self):
        if self.model_type == "lightgbm":
            try:
                from lightgbm import LGBMRegressor
            except ImportError as e:
                raise ImportError("lightgbm is required. Install with: pip install lightgbm") from e
            return LGBMRegressor(**self.params, verbose=-1)
        if self.model_type == "ridge":
            return Ridge(**self.params)
        raise ValueError(f"Unknown model_type: {self.model_type}")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ReturnPredictor":
        self.feature_names_ = list(X.columns)
        self.estimator_ = self._make_estimator()

        if self.model_type == "ridge":
            self.scaler_ = StandardScaler()
            X_arr = self.scaler_.fit_transform(X.values)
        else:
            X_arr = X.values

        self.estimator_.fit(X_arr, y.values)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.estimator_ is None:
            raise RuntimeError("Model not fitted")
        X = X[self.feature_names_]
        if self.scaler_ is not None:
            X_arr = self.scaler_.transform(X.values)
        else:
            X_arr = X.values
        return self.estimator_.predict(X_arr)

    def feature_importance(self) -> pd.Series:
        if self.estimator_ is None:
            raise RuntimeError("Model not fitted")
        if self.model_type == "lightgbm":
            vals = self.estimator_.feature_importances_
        elif self.model_type == "ridge":
            vals = np.abs(self.estimator_.coef_)
        else:
            return pd.Series(dtype=float)
        return pd.Series(vals, index=self.feature_names_).sort_values(ascending=False)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        ensure_dir(path.parent)
        joblib.dump(self, path)
        logger.info("Saved model to %s", path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ReturnPredictor":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Loaded object is not a {cls.__name__}")
        return obj


# ---------- data preparation ----------

def prepare_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Drop rows with missing target or feature values; return X, y."""
    feat_cols = feature_columns(df)
    needed = feat_cols + ["target"]
    clean = df[needed].replace([np.inf, -np.inf], np.nan).dropna()
    X = clean[feat_cols]
    y = clean["target"]
    return X, y


# ---------- walk-forward validation ----------

def walk_forward_splits(
    n: int,
    n_splits: int = 5,
    test_size: int = 60,
    min_train_size: int = 252,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate expanding-window train/test index splits for time-series CV."""
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    total_test = n_splits * test_size
    first_test_start = max(min_train_size, n - total_test)
    if first_test_start >= n:
        return splits

    for i in range(n_splits):
        test_start = first_test_start + i * test_size
        test_end = min(test_start + test_size, n)
        if test_start >= test_end:
            break
        train_idx = np.arange(0, test_start)
        test_idx = np.arange(test_start, test_end)
        splits.append((train_idx, test_idx))
    return splits


def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str,
    model_params: Dict[str, Any],
    val_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Run walk-forward CV and return aggregated metrics + per-fold details."""
    splits = walk_forward_splits(
        n=len(X),
        n_splits=val_cfg.get("n_splits", 5),
        test_size=val_cfg.get("test_size", 60),
        min_train_size=val_cfg.get("min_train_size", 252),
    )
    if not splits:
        raise ValueError("Not enough data for cross-validation with given config")

    fold_records: List[Dict[str, float]] = []
    oos_preds = pd.Series(index=X.index, dtype=float)

    for k, (tr, te) in enumerate(splits, start=1):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te = X.iloc[te], y.iloc[te]

        model = ReturnPredictor(model_type=model_type, params=dict(model_params))
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        oos_preds.iloc[te] = preds

        ic, _ = spearmanr(preds, y_te.values)
        ic = float(ic) if not np.isnan(ic) else 0.0
        rmse = float(np.sqrt(np.mean((preds - y_te.values) ** 2)))
        # directional hit rate
        hit = float(np.mean(np.sign(preds) == np.sign(y_te.values)))

        fold_records.append(
            {
                "fold": k,
                "train_size": len(tr),
                "test_size": len(te),
                "ic": ic,
                "rmse": rmse,
                "hit_rate": hit,
            }
        )
        logger.info(
            "Fold %d: train=%d test=%d IC=%.4f RMSE=%.5f hit=%.3f",
            k, len(tr), len(te), ic, rmse, hit,
        )

    folds_df = pd.DataFrame(fold_records)
    summary = {
        "mean_ic": float(folds_df["ic"].mean()),
        "mean_rmse": float(folds_df["rmse"].mean()),
        "mean_hit_rate": float(folds_df["hit_rate"].mean()),
        "n_folds": len(folds_df),
    }
    return {"folds": folds_df, "oos_preds": oos_preds.dropna(), "summary": summary}


# ---------- top-level training ----------

def train_final(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str,
    model_params: Dict[str, Any],
) -> ReturnPredictor:
    """Train a final model on all available data."""
    model = ReturnPredictor(model_type=model_type, params=dict(model_params))
    model.fit(X, y)
    return model
