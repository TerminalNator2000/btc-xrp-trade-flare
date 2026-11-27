"""Causal technical indicators and candle wick metrics (zero lookahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import IndicatorConfig


def compute_candle_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute body, total range, upper/lower wicks, and wick ratios for each candle."""
    out = df.copy()
    o = out["open"].astype("float64")
    h = out["high"].astype("float64")
    l = out["low"].astype("float64")
    c = out["close"].astype("float64")

    body = (c - o).abs()
    total_range = h - l
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l

    safe_range = total_range.replace(0.0, np.nan)
    upper_wick_ratio = (upper_wick / safe_range).fillna(0.0)
    lower_wick_ratio = (lower_wick / safe_range).fillna(0.0)

    upper_wick_body_ratio = pd.Series(
        np.where(body > 0.0, upper_wick / body, np.where(upper_wick > 0.0, np.inf, 0.0)),
        index=out.index,
        dtype="float64",
    )
    lower_wick_body_ratio = pd.Series(
        np.where(body > 0.0, lower_wick / body, np.where(lower_wick > 0.0, np.inf, 0.0)),
        index=out.index,
        dtype="float64",
    )

    out["body"] = body
    out["total_range"] = total_range
    out["upper_wick"] = upper_wick
    out["lower_wick"] = lower_wick
    out["upper_wick_ratio"] = upper_wick_ratio
    out["lower_wick_ratio"] = lower_wick_ratio
    out["upper_wick_body_ratio"] = upper_wick_body_ratio
    out["lower_wick_body_ratio"] = lower_wick_body_ratio
    return out


def compute_bollinger_bands(
    close: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Compute Bollinger Bands (middle SMA, upper, lower), %B, and bandwidth.

    Uses population standard deviation (ddof=0) over the rolling window.
    """
    mid = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std

    band_width_abs = upper - lower
    bandwidth = band_width_abs / mid.replace(0.0, np.nan)
    percent_b = pd.Series(
        np.where(
            band_width_abs > 0.0,
            (close - lower) / band_width_abs,
            np.where(mid.notna(), 0.5, np.nan),
        ),
        index=close.index,
        dtype="float64",
    )

    return pd.DataFrame(
        {
            "bb_middle": mid,
            "bb_upper": upper,
            "bb_lower": lower,
            "bb_bandwidth": bandwidth,
            "bb_percent_b": percent_b,
        },
        index=close.index,
    )


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder's Average True Range (SMA-seeded RMA, strictly causal)."""
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    prev_close = df["close"].astype("float64").shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = pd.Series(np.nan, index=df.index, dtype="float64")
    if len(df) < period:
        return atr

    tr_vals = tr.to_numpy(dtype="float64")
    atr_vals = np.full(len(df), np.nan, dtype="float64")
    seed = float(np.mean(tr_vals[:period]))
    atr_vals[period - 1] = seed
    prev = seed
    for i in range(period, len(df)):
        prev = ((prev * (period - 1)) + tr_vals[i]) / period
        atr_vals[i] = prev

    atr.iloc[:] = atr_vals
    return atr


def add_indicators(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """Compute all closed-candle technical indicators and wick metrics."""
    out = compute_candle_metrics(df)
    bb = compute_bollinger_bands(out["close"], period=cfg.bb_period, num_std=cfg.bb_std)
    for col in bb.columns:
        out[col] = bb[col]

    out["sma_50"] = out["close"].rolling(window=cfg.sma_period, min_periods=cfg.sma_period).mean()
    out["atr"] = compute_atr(out, period=cfg.atr_period)
    out["vol_sma"] = out["volume"].rolling(window=cfg.volume_period, min_periods=cfg.volume_period).mean()
    return out
