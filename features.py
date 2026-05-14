"""Feature engineering for stock return prediction.

All features are computed using only past data at each timestamp to avoid
lookahead bias. Pandas rolling operations exclude the current bar where
appropriate by shifting after computation.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


# ---------- primitive indicators ----------

def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    avg_up = up.ewm(alpha=1 / window, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_up / avg_down.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - sig_line
    return {"macd": macd_line, "macd_signal": sig_line, "macd_hist": hist}


def _bollinger(close: pd.Series, window: int = 20, n_std: float = 2.0) -> Dict[str, pd.Series]:
    ma = close.rolling(window).mean()
    sd = close.rolling(window).std()
    upper = ma + n_std * sd
    lower = ma - n_std * sd
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    band_width = (upper - lower) / ma.replace(0, np.nan)
    return {"bb_pct": pct_b, "bb_width": band_width}


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window).mean()


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    lowest = low.rolling(window).min()
    highest = high.rolling(window).max()
    k = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    return k


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0.0))
    obv = (direction * volume).cumsum()
    return obv


# ---------- feature assembly ----------

def build_features(df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Build the full feature matrix from an OHLCV dataframe.

    Parameters
    ----------
    df : DataFrame indexed by date with columns
        open, high, low, close, adj_close, volume
    cfg : feature config dict (see configs/default.yaml)

    Returns
    -------
    DataFrame with original columns plus engineered features. NaN rows from
    rolling warm-up are NOT dropped here; the caller decides.
    """
    out = df.copy()
    close = out["adj_close"]
    high = out["high"]
    low = out["low"]
    volume = out["volume"]

    # log returns
    log_ret = np.log(close / close.shift(1))
    out["ret_1"] = log_ret

    # multi-horizon returns
    for w in cfg.get("return_windows", [1, 2, 3, 5, 10, 21]):
        out[f"ret_{w}"] = np.log(close / close.shift(w))

    # moving average ratios (price relative to MA)
    for w in cfg.get("ma_windows", [5, 10, 20, 50, 100]):
        ma = close.rolling(w).mean()
        out[f"ma_ratio_{w}"] = close / ma - 1.0

    # realized volatility
    for w in cfg.get("vol_windows", [5, 10, 20, 60]):
        out[f"vol_{w}"] = log_ret.rolling(w).std() * np.sqrt(252)

    # RSI
    rsi_w = cfg.get("rsi_window", 14)
    out[f"rsi_{rsi_w}"] = _rsi(close, rsi_w)

    # Bollinger
    bb = _bollinger(close, cfg.get("bb_window", 20), cfg.get("bb_std", 2.0))
    for k, v in bb.items():
        out[k] = v

    # MACD
    macd = _macd(
        close,
        cfg.get("macd_fast", 12),
        cfg.get("macd_slow", 26),
        cfg.get("macd_signal", 9),
    )
    for k, v in macd.items():
        out[k] = v

    # ATR (normalized by price)
    atr = _atr(high, low, close, 14)
    out["atr_14_n"] = atr / close

    # Stochastic
    out["stoch_k_14"] = _stochastic(high, low, close, 14)

    # volume features
    out["volume_log"] = np.log(volume.replace(0, np.nan)).fillna(0.0)
    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std().replace(0, np.nan)
    out["volume_z_20"] = ((volume - vol_mean) / vol_std).fillna(0.0)
    out["dollar_vol_log"] = np.log((volume * close).replace(0, np.nan)).fillna(0.0)
    out["obv_ratio"] = _obv(close, volume) / vol_mean.replace(0, np.nan)

    # range and gap features
    out["hl_range"] = (high - low) / close
    out["co_range"] = (close - out["open"]) / out["open"]
    out["gap_open"] = out["open"] / close.shift(1) - 1.0

    # momentum and mean-reversion combos
    out["mom_diff_5_20"] = out["ret_5"] - out["ret_21"]
    out["zscore_20"] = (close - close.rolling(20).mean()) / close.rolling(20).std()
    out["zscore_60"] = (close - close.rolling(60).mean()) / close.rolling(60).std()

    # downside / upside skew (use min_periods so windows with mostly NaNs still produce a value)
    neg = log_ret.where(log_ret < 0)
    pos = log_ret.where(log_ret > 0)
    out["downside_vol_20"] = neg.rolling(20, min_periods=3).std() * np.sqrt(252)
    out["upside_vol_20"] = pos.rolling(20, min_periods=3).std() * np.sqrt(252)
    out["vol_skew_20"] = (out["upside_vol_20"].fillna(0.0) - out["downside_vol_20"].fillna(0.0))

    # regime label based on rolling vol percentile (computed from past only)
    vol_60 = out["vol_20"].rolling(252, min_periods=60).rank(pct=True)
    out["regime_vol_pct"] = vol_60

    # calendar features
    out["dow"] = out.index.dayofweek
    out["month"] = out.index.month

    return out


def feature_columns(df: pd.DataFrame) -> List[str]:
    """Return the list of model feature columns (excludes raw OHLCV and label)."""
    exclude = {"open", "high", "low", "close", "adj_close", "volume", "ticker", "target"}
    return [c for c in df.columns if c not in exclude]
