# Stock Return Predictor

A quantitative machine learning system for predicting short-term stock returns using engineered technical features, regime detection, and gradient boosting models. Includes a full backtesting engine, walk-forward validation, and risk-adjusted performance metrics.

## Features

- **Data pipeline**: Pulls historical OHLCV data via `yfinance` with automatic caching
- **Feature engineering**: 40+ engineered features covering momentum, volatility, mean reversion, volume, and microstructure signals
- **Regime detection**: Volatility-clustered market regime labels using rolling statistics
- **Models**: LightGBM and Ridge regression with walk-forward cross-validation
- **Backtester**: Realistic backtest with transaction costs, position sizing, and slippage
- **Metrics**: Sharpe, Sortino, Calmar, max drawdown, hit rate, information coefficient
- **CLI**: Train, predict, and backtest from the command line

## Installation

```bash
git clone <your-repo-url>
cd stock-predictor
pip install -r requirements.txt
```

Requires Python 3.9 or newer.

## Quick Start

Train and backtest on a single ticker:

```bash
python -m src.cli train --ticker AAPL --start 2015-01-01 --end 2024-12-31
python -m src.cli backtest --ticker AAPL --start 2023-01-01 --end 2024-12-31
python -m src.cli predict --ticker AAPL
```

Run on a basket of tickers:

```bash
python -m src.cli train --tickers AAPL,MSFT,GOOGL,NVDA,AMZN --start 2018-01-01
```

## Project Layout

```
stock-predictor/
├── src/
│   ├── data_loader.py      # Data download and caching
│   ├── features.py         # Technical and statistical features
│   ├── labels.py           # Target return construction
│   ├── model.py            # Training and prediction
│   ├── backtest.py         # Backtesting engine
│   ├── metrics.py          # Performance metrics
│   ├── utils.py            # Helpers and config
│   └── cli.py              # Command line interface
├── configs/
│   └── default.yaml        # Default hyperparameters
├── tests/
│   └── test_pipeline.py    # Unit tests
└── requirements.txt
```

## Configuration

Edit `configs/default.yaml` to change the prediction horizon, feature windows, model hyperparameters, or backtest assumptions.

## Methodology

The model predicts the next N-day forward return. Features are constructed only from information available at time `t` to prevent lookahead bias. Walk-forward validation expands the training window forward in time, retraining at each step. The backtest applies a long-short signal where positions are sized proportional to predicted return rank, with transaction costs deducted on every rebalance.

## Performance Notes

Stock return prediction is a hard problem with low signal-to-noise ratios. Realistic out-of-sample R² values are typically in the 0.5–3% range, and Sharpe ratios above 1.0 on liquid equities are uncommon without careful execution modeling. This project demonstrates the methodology end-to-end; expect to extend the feature set and universe selection for production use.

## License

MIT
