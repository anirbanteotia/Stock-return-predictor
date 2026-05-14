"""Data acquisition layer with on-disk caching."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from .utils import ensure_dir, get_logger

logger = get_logger(__name__)


def _cache_key(ticker: str, start: str, end: str) -> str:
    raw = f"{ticker.upper()}_{start}_{end}".encode()
    return hashlib.md5(raw).hexdigest()[:12]


def _cache_path(cache_dir: Path, ticker: str, start: str, end: str) -> Path:
    key = _cache_key(ticker, start, end)
    return cache_dir / f"{ticker.upper()}_{key}.parquet"


def load_ticker(
    ticker: str,
    start: str = "2015-01-01",
    end: Optional[str] = None,
    cache_dir: str | Path = "data/cache",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load OHLCV history for a single ticker with disk cache.

    Returns a DataFrame indexed by date with columns:
    open, high, low, close, adj_close, volume.
    """
    end = end or datetime.today().strftime("%Y-%m-%d")
    cache_dir = ensure_dir(cache_dir)
    cache_file = _cache_path(cache_dir, ticker, start, end)

    if cache_file.exists() and not force_refresh:
        logger.info("Loading %s from cache (%s)", ticker, cache_file.name)
        df = pd.read_parquet(cache_file)
        return df

    logger.info("Downloading %s from yfinance (%s to %s)", ticker, start, end)
    try:
        import yfinance as yf
    except ImportError as e:
        raise ImportError("yfinance is required. Install with: pip install yfinance") from e

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=False,
        threads=False,
    )

    if raw is None or raw.empty:
        raise ValueError(f"No data returned for {ticker} between {start} and {end}")

    # yfinance may return a MultiIndex on columns; flatten it
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = pd.DataFrame(
        {
            "open": raw["Open"].astype(float),
            "high": raw["High"].astype(float),
            "low": raw["Low"].astype(float),
            "close": raw["Close"].astype(float),
            "adj_close": raw["Adj Close"].astype(float) if "Adj Close" in raw.columns else raw["Close"].astype(float),
            "volume": raw["Volume"].astype(float),
        }
    )
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df.dropna()

    df.to_parquet(cache_file)
    logger.info("Cached %d rows for %s", len(df), ticker)
    return df


def load_universe(
    tickers: Iterable[str],
    start: str = "2015-01-01",
    end: Optional[str] = None,
    cache_dir: str | Path = "data/cache",
) -> pd.DataFrame:
    """Load a panel of tickers, concatenated with a 'ticker' column."""
    frames: List[pd.DataFrame] = []
    for t in tickers:
        try:
            df = load_ticker(t, start=start, end=end, cache_dir=cache_dir)
            df = df.assign(ticker=t.upper())
            frames.append(df)
        except Exception as e:
            logger.warning("Skipping %s due to error: %s", t, e)
    if not frames:
        raise ValueError("No tickers loaded successfully")
    panel = pd.concat(frames, axis=0).sort_index()
    return panel
