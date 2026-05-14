"""Vectorized long-short backtester with transaction costs.

The strategy converts a prediction series into a target position in [-1, +1]
based on percentile thresholds, then computes daily PnL using the realized
next-day return. Transaction costs and slippage are charged on position
changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from .metrics import summarize
from .utils import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    """Container for backtest output."""

    returns: pd.Series
    equity: pd.Series
    positions: pd.Series
    trades: pd.Series
    metrics: Dict[str, float]


def _signal_to_position(
    signal: pd.Series,
    long_thr: float,
    short_thr: float,
    lookback: int = 252,
) -> pd.Series:
    """Map signal values to positions in [-1, +1] using a rolling percentile.

    Rolling rank uses only past values, so the position at time t depends
    only on signals up to and including t.
    """
    pct = signal.rolling(lookback, min_periods=20).rank(pct=True)
    pos = pd.Series(0.0, index=signal.index)
    pos[pct >= long_thr] = 1.0
    pos[pct <= short_thr] = -1.0
    return pos


def run_backtest(
    df: pd.DataFrame,
    predictions: pd.Series,
    cfg: Dict,
) -> BacktestResult:
    """Run a backtest given OHLCV data and a prediction series.

    Parameters
    ----------
    df : DataFrame with at least 'adj_close', indexed by date
    predictions : prediction at time t for forward return
    cfg : backtest config dict

    Returns
    -------
    BacktestResult
    """
    long_thr = cfg.get("long_threshold", 0.6)
    short_thr = cfg.get("short_threshold", 0.4)
    cost_bps = cfg.get("transaction_cost_bps", 5)
    slip_bps = cfg.get("slippage_bps", 2)
    max_pos = cfg.get("max_position", 1.0)
    rebalance = max(1, int(cfg.get("rebalance_freq", 1)))
    capital = cfg.get("initial_capital", 100_000)

    # align
    idx = predictions.index.intersection(df.index)
    if len(idx) == 0:
        raise ValueError("No overlap between predictions and price data")
    close = df.loc[idx, "adj_close"]
    sig = predictions.loc[idx]

    # daily realized return at t+1 (use simple returns for compounding)
    daily_ret = close.pct_change().shift(-1)

    # target position per day
    target_pos = _signal_to_position(sig, long_thr, short_thr) * max_pos

    # apply rebalance frequency: only update on rebalance days, hold otherwise
    held = target_pos.copy()
    if rebalance > 1:
        mask = np.arange(len(held)) % rebalance != 0
        held[mask] = np.nan
        held = held.ffill().fillna(0.0)

    # PnL: position at t earns return from t to t+1
    gross_ret = held * daily_ret

    # transaction costs on position changes
    pos_change = held.diff().abs().fillna(held.abs())
    cost_per_change = (cost_bps + slip_bps) / 10_000.0
    costs = pos_change * cost_per_change

    net_ret = (gross_ret - costs).dropna()
    equity = (1.0 + net_ret).cumprod() * capital

    trades = pos_change[pos_change > 0]
    metrics = summarize(net_ret, equity)
    metrics["n_trades"] = int(len(trades))
    metrics["avg_position"] = float(held.abs().mean())
    metrics["pct_time_in_market"] = float((held != 0).mean())

    logger.info(
        "Backtest done: total_return=%.2f%% sharpe=%.2f max_dd=%.2f%%",
        metrics["total_return"] * 100,
        metrics["sharpe"],
        metrics["max_drawdown"] * 100,
    )

    return BacktestResult(
        returns=net_ret,
        equity=equity,
        positions=held,
        trades=trades,
        metrics=metrics,
    )


def buy_and_hold(df: pd.DataFrame, capital: float = 100_000.0) -> BacktestResult:
    """Reference buy-and-hold benchmark on the same date range."""
    close = df["adj_close"]
    ret = close.pct_change().dropna()
    equity = (1.0 + ret).cumprod() * capital
    metrics = summarize(ret, equity)
    return BacktestResult(
        returns=ret,
        equity=equity,
        positions=pd.Series(1.0, index=ret.index),
        trades=pd.Series(dtype=float),
        metrics=metrics,
    )
