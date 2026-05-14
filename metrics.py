"""Performance and risk metrics for backtest evaluation."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def annualized_return(returns: pd.Series) -> float:
    if len(returns) == 0:
        return 0.0
    total = (1.0 + returns).prod()
    years = len(returns) / TRADING_DAYS
    if years <= 0:
        return 0.0
    return float(total ** (1.0 / years) - 1.0)


def annualized_volatility(returns: pd.Series) -> float:
    if len(returns) < 2:
        return 0.0
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    if len(returns) < 2:
        return 0.0
    excess = returns - rf / TRADING_DAYS
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    if len(returns) < 2:
        return 0.0
    excess = returns - rf / TRADING_DAYS
    downside = excess[excess < 0]
    if len(downside) < 2:
        return 0.0
    dd_std = downside.std(ddof=1)
    if dd_std == 0 or np.isnan(dd_std):
        return 0.0
    return float(excess.mean() / dd_std * np.sqrt(TRADING_DAYS))


def max_drawdown(equity: pd.Series) -> float:
    if len(equity) == 0:
        return 0.0
    roll_max = equity.cummax()
    drawdown = equity / roll_max - 1.0
    return float(drawdown.min())


def calmar_ratio(returns: pd.Series, equity: pd.Series) -> float:
    mdd = abs(max_drawdown(equity))
    if mdd == 0:
        return 0.0
    return float(annualized_return(returns) / mdd)


def hit_rate(returns: pd.Series) -> float:
    nonzero = returns[returns != 0]
    if len(nonzero) == 0:
        return 0.0
    return float((nonzero > 0).mean())


def summarize(returns: pd.Series, equity: pd.Series) -> Dict[str, float]:
    """Return a dict of standard portfolio performance metrics."""
    return {
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1.0) if len(equity) > 0 else 0.0,
        "ann_return": annualized_return(returns),
        "ann_volatility": annualized_volatility(returns),
        "sharpe": sharpe_ratio(returns),
        "sortino": sortino_ratio(returns),
        "max_drawdown": max_drawdown(equity),
        "calmar": calmar_ratio(returns, equity),
        "hit_rate": hit_rate(returns),
        "n_days": int(len(returns)),
    }
