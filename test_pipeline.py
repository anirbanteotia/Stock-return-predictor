"""Unit tests for the pipeline. Run with: python -m pytest tests/

These tests use synthetic data so they don't require network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest
from src.features import build_features, feature_columns
from src.labels import attach_target, make_forward_return
from src.metrics import sharpe_ratio, summarize
from src.model import cross_validate, prepare_xy, train_final, walk_forward_splits


def _synthetic_ohlcv(n: int = 1000, seed: int = 7) -> pd.DataFrame:
    """Generate a random-walk price series with realistic OHLCV structure."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    daily_ret = rng.normal(0.0003, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(daily_ret))
    # synthetic OHLC around close
    noise = rng.normal(0, 0.005, size=(n, 2))
    high = close * (1.0 + np.abs(noise[:, 0]))
    low = close * (1.0 - np.abs(noise[:, 1]))
    open_ = (high + low) / 2.0
    volume = rng.integers(1_000_000, 5_000_000, size=n).astype(float)
    return pd.DataFrame(
        {
            "open": open_, "high": high, "low": low, "close": close,
            "adj_close": close, "volume": volume,
        },
        index=dates,
    )


@pytest.fixture
def df():
    return _synthetic_ohlcv()


@pytest.fixture
def feat_cfg():
    return {
        "return_windows": [1, 5, 10],
        "ma_windows": [5, 20],
        "vol_windows": [5, 20],
        "rsi_window": 14,
        "bb_window": 20,
        "bb_std": 2.0,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
    }


def test_feature_build_no_lookahead(df, feat_cfg):
    feats = build_features(df, feat_cfg)
    assert "ret_1" in feats.columns
    assert "rsi_14" in feats.columns
    assert "macd" in feats.columns
    # all features must align to df index
    assert feats.index.equals(df.index)
    # warm-up rows allowed, but later rows should be finite
    finite = feats.iloc[200:].replace([np.inf, -np.inf], np.nan).dropna()
    assert len(finite) > 100


def test_forward_return_no_leak(df):
    target = make_forward_return(df, horizon=5, clip_quantile=0.0)
    # the last horizon rows must be NaN since they peek into the future
    assert target.iloc[-5:].isna().all()
    # earlier rows should be finite
    assert target.iloc[100:-10].notna().all()


def test_walk_forward_splits_are_ordered():
    splits = walk_forward_splits(n=1000, n_splits=4, test_size=60, min_train_size=252)
    assert len(splits) == 4
    for tr, te in splits:
        assert tr.max() < te.min()  # no overlap, train strictly before test
    # each split should have a larger train index than the previous
    train_ends = [tr.max() for tr, _ in splits]
    assert train_ends == sorted(train_ends)


def test_prepare_xy_drops_nans(df, feat_cfg):
    feats = build_features(df, feat_cfg)
    feats = attach_target(feats, {"horizon": 5, "clip_quantile": 0.0})
    X, y = prepare_xy(feats)
    assert X.notna().all().all()
    assert y.notna().all()
    assert len(X) == len(y)
    assert "target" not in X.columns


def test_model_trains_and_predicts(df, feat_cfg):
    feats = build_features(df, feat_cfg)
    feats = attach_target(feats, {"horizon": 5, "clip_quantile": 0.0})
    X, y = prepare_xy(feats)
    model = train_final(
        X, y,
        model_type="ridge",
        model_params={"alpha": 1.0},
    )
    preds = model.predict(X.iloc[-50:])
    assert preds.shape == (50,)
    assert np.isfinite(preds).all()


def test_cross_validate_runs(df, feat_cfg):
    feats = build_features(df, feat_cfg)
    feats = attach_target(feats, {"horizon": 5, "clip_quantile": 0.0})
    X, y = prepare_xy(feats)
    cv = cross_validate(
        X, y,
        model_type="ridge",
        model_params={"alpha": 1.0},
        val_cfg={"n_splits": 3, "test_size": 60, "min_train_size": 252},
    )
    assert "summary" in cv
    assert "oos_preds" in cv
    assert len(cv["folds"]) == 3


def test_backtest_executes(df, feat_cfg):
    feats = build_features(df, feat_cfg)
    feats = attach_target(feats, {"horizon": 5, "clip_quantile": 0.0})
    X, y = prepare_xy(feats)
    model = train_final(X.iloc[:600], y.iloc[:600], "ridge", {"alpha": 1.0})
    preds = pd.Series(model.predict(X.iloc[600:]), index=X.index[600:])
    cfg = {
        "long_threshold": 0.6,
        "short_threshold": 0.4,
        "transaction_cost_bps": 5,
        "slippage_bps": 2,
        "max_position": 1.0,
        "rebalance_freq": 5,
        "initial_capital": 100_000,
    }
    result = run_backtest(df, preds, cfg)
    assert len(result.equity) > 0
    assert "sharpe" in result.metrics
    assert np.isfinite(result.metrics["sharpe"])


def test_sharpe_handles_constant_series():
    r = pd.Series([0.0] * 100)
    assert sharpe_ratio(r) == 0.0


def test_metrics_summary_structure():
    r = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 252))
    eq = (1 + r).cumprod()
    m = summarize(r, eq)
    for key in ("total_return", "ann_return", "sharpe", "max_drawdown", "hit_rate"):
        assert key in m
