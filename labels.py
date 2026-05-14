"""Target label construction for forward returns."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def make_forward_return(df: pd.DataFrame, horizon: int = 5, clip_quantile: float = 0.005) -> pd.Series:
    """Compute the forward log return over `horizon` trading days.

    Uses adjusted close. Optionally clips extreme returns to limit the
    influence of outliers when training a regression model.
    """
    close = df["adj_close"]
    fwd = np.log(close.shift(-horizon) / close)

    if clip_quantile and 0.0 < clip_quantile < 0.5:
        lo = fwd.quantile(clip_quantile)
        hi = fwd.quantile(1.0 - clip_quantile)
        fwd = fwd.clip(lower=lo, upper=hi)

    fwd.name = "target"
    return fwd


def attach_target(df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Attach the forward-return target to a feature dataframe."""
    horizon = cfg.get("horizon", 5)
    clip = cfg.get("clip_quantile", 0.005)
    out = df.copy()
    out["target"] = make_forward_return(out, horizon=horizon, clip_quantile=clip)
    return out
