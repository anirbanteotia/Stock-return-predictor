"""Utility helpers: config loading, logging, path management."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    """Load YAML configuration into a dictionary."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist, return as Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_logger(name: str = "stock_predictor", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger that does not duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def project_root() -> Path:
    """Return repository root assuming this file lives in src/."""
    return Path(__file__).resolve().parent.parent
