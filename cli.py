"""Command line interface for the stock return predictor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .backtest import buy_and_hold, run_backtest
from .data_loader import load_ticker, load_universe
from .features import build_features
from .labels import attach_target
from .model import ReturnPredictor, cross_validate, prepare_xy, train_final
from .utils import ensure_dir, get_logger, load_config, project_root

logger = get_logger(__name__)


def _parse_tickers(args) -> List[str]:
    if args.tickers:
        return [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if args.ticker:
        return [args.ticker.strip().upper()]
    raise SystemExit("Provide --ticker or --tickers")


def _build_dataset(tickers: List[str], cfg: Dict, start: str, end: str) -> pd.DataFrame:
    """Build a feature+target dataset for one or many tickers."""
    frames = []
    for t in tickers:
        try:
            raw = load_ticker(t, start=start, end=end, cache_dir=cfg["data"]["cache_dir"])
            feats = build_features(raw, cfg["features"])
            feats = attach_target(feats, cfg["labels"])
            feats["ticker"] = t
            frames.append(feats)
        except Exception as e:
            logger.warning("Skipping %s: %s", t, e)
    if not frames:
        raise SystemExit("No tickers loaded successfully")
    out = pd.concat(frames, axis=0).sort_index()
    return out


def cmd_train(args) -> None:
    cfg = load_config(args.config)
    tickers = _parse_tickers(args)
    start = args.start or cfg["data"]["start_date"]
    end = args.end or cfg["data"].get("end_date")

    logger.info("Building dataset for %s", tickers)
    dataset = _build_dataset(tickers, cfg, start, end)

    X, y = prepare_xy(dataset)
    logger.info("Dataset shape: X=%s y=%s", X.shape, y.shape)

    model_type = cfg["model"]["type"]
    model_params = cfg["model"][model_type]

    cv = cross_validate(X, y, model_type, model_params, cfg["validation"])
    logger.info("CV summary: %s", json.dumps(cv["summary"], indent=2))

    final = train_final(X, y, model_type, model_params)

    model_dir = ensure_dir(cfg["paths"]["model_dir"])
    tag = "_".join(tickers[:3]) + ("_etc" if len(tickers) > 3 else "")
    model_path = model_dir / f"model_{tag}_{model_type}.joblib"
    final.save(model_path)

    out_dir = ensure_dir(cfg["paths"]["output_dir"])
    cv["folds"].to_csv(out_dir / f"cv_folds_{tag}.csv", index=False)
    with open(out_dir / f"cv_summary_{tag}.json", "w") as f:
        json.dump(cv["summary"], f, indent=2)

    importance = final.feature_importance()
    importance.head(20).to_csv(out_dir / f"feature_importance_{tag}.csv", header=["importance"])
    logger.info("Top 10 features:\n%s", importance.head(10).to_string())

    print("\n=== Training complete ===")
    print(f"Model saved: {model_path}")
    print(f"Mean IC : {cv['summary']['mean_ic']:+.4f}")
    print(f"Mean RMSE: {cv['summary']['mean_rmse']:.5f}")
    print(f"Mean hit rate: {cv['summary']['mean_hit_rate']:.3f}")


def cmd_predict(args) -> None:
    cfg = load_config(args.config)
    tickers = _parse_tickers(args)

    model_dir = Path(cfg["paths"]["model_dir"])
    if args.model:
        model_path = Path(args.model)
    else:
        candidates = sorted(model_dir.glob("model_*.joblib"))
        if not candidates:
            raise SystemExit("No trained model found. Run `train` first.")
        model_path = candidates[-1]
    logger.info("Loading model: %s", model_path)
    model = ReturnPredictor.load(model_path)

    end = args.end or cfg["data"].get("end_date")
    start = args.start or "2022-01-01"

    rows = []
    for t in tickers:
        raw = load_ticker(t, start=start, end=end, cache_dir=cfg["data"]["cache_dir"])
        feats = build_features(raw, cfg["features"])
        clean = feats[model.feature_names_].replace([np.inf, -np.inf], np.nan).dropna()
        if clean.empty:
            logger.warning("No usable rows for %s", t)
            continue
        last_row = clean.iloc[[-1]]
        pred = float(model.predict(last_row)[0])
        rows.append(
            {
                "ticker": t,
                "as_of": str(last_row.index[-1].date()),
                "predicted_log_return": pred,
                "predicted_pct_return": float(np.expm1(pred)),
            }
        )

    if not rows:
        print("No predictions produced.")
        return

    df_out = pd.DataFrame(rows).sort_values("predicted_log_return", ascending=False)
    out_dir = ensure_dir(cfg["paths"]["output_dir"])
    df_out.to_csv(out_dir / "predictions.csv", index=False)
    print("\n=== Predictions ===")
    print(df_out.to_string(index=False))


def cmd_backtest(args) -> None:
    cfg = load_config(args.config)
    tickers = _parse_tickers(args)
    if len(tickers) != 1:
        logger.warning("Backtest currently runs on the first ticker only: %s", tickers[0])
    ticker = tickers[0]

    start = args.start or cfg["data"]["start_date"]
    end = args.end or cfg["data"].get("end_date")

    raw = load_ticker(ticker, start=start, end=end, cache_dir=cfg["data"]["cache_dir"])
    feats = build_features(raw, cfg["features"])
    feats = attach_target(feats, cfg["labels"])
    X, y = prepare_xy(feats)

    # walk-forward out-of-sample predictions
    cv = cross_validate(
        X, y,
        cfg["model"]["type"],
        cfg["model"][cfg["model"]["type"]],
        cfg["validation"],
    )
    oos = cv["oos_preds"]
    logger.info("Backtesting on %d OOS days", len(oos))

    result = run_backtest(raw, oos, cfg["backtest"])
    bh = buy_and_hold(raw.loc[oos.index.min() : oos.index.max()], cfg["backtest"]["initial_capital"])

    print("\n=== Strategy ===")
    for k, v in result.metrics.items():
        if isinstance(v, float):
            print(f"  {k:22s}: {v:.4f}")
        else:
            print(f"  {k:22s}: {v}")

    print("\n=== Buy & Hold ===")
    for k, v in bh.metrics.items():
        if isinstance(v, float):
            print(f"  {k:22s}: {v:.4f}")
        else:
            print(f"  {k:22s}: {v}")

    out_dir = ensure_dir(cfg["paths"]["output_dir"])
    pd.DataFrame(
        {
            "strategy_equity": result.equity,
            "buy_hold_equity": bh.equity.reindex(result.equity.index),
            "strategy_return": result.returns,
            "position": result.positions.reindex(result.returns.index),
        }
    ).to_csv(out_dir / f"backtest_{ticker}.csv")
    with open(out_dir / f"backtest_metrics_{ticker}.json", "w") as f:
        json.dump(
            {"strategy": result.metrics, "buy_hold": bh.metrics},
            f, indent=2, default=float,
        )

    if args.plot:
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(11, 5))
            result.equity.plot(ax=ax, label="Strategy")
            bh.equity.reindex(result.equity.index).plot(ax=ax, label="Buy & Hold")
            ax.set_title(f"{ticker} equity curve")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            plot_path = out_dir / f"backtest_{ticker}.png"
            fig.savefig(plot_path, dpi=120)
            print(f"\nPlot saved: {plot_path}")
        except ImportError:
            logger.warning("matplotlib not installed; skipping plot")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stock-predictor",
        description="ML-driven stock return predictor with backtesting",
    )
    parser.add_argument("--config", default=str(project_root() / "configs" / "default.yaml"))
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--ticker", help="Single ticker symbol, e.g. AAPL")
        p.add_argument("--tickers", help="Comma-separated tickers, e.g. AAPL,MSFT")
        p.add_argument("--start", help="Start date YYYY-MM-DD")
        p.add_argument("--end", help="End date YYYY-MM-DD")

    p_train = sub.add_parser("train", help="Train model with walk-forward CV")
    add_common(p_train)
    p_train.set_defaults(func=cmd_train)

    p_pred = sub.add_parser("predict", help="Predict next-period return for tickers")
    add_common(p_pred)
    p_pred.add_argument("--model", help="Path to model file (defaults to latest)")
    p_pred.set_defaults(func=cmd_predict)

    p_bt = sub.add_parser("backtest", help="Run walk-forward backtest")
    add_common(p_bt)
    p_bt.add_argument("--plot", action="store_true", help="Save equity curve plot")
    p_bt.set_defaults(func=cmd_backtest)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
