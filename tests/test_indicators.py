"""Hand-computable unit tests for Bollinger Bands, wick metrics, and ATR."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.indicators import compute_atr, compute_bollinger_bands, compute_candle_metrics


def test_bollinger_bands_hand_computable() -> None:
    """Verify 4-period, 2-std Bollinger Bands, %B, and bandwidth against exact hand math."""
    # Window [2, 4, 4, 6]: mean = 4.0, deviations = [-2, 0, 0, +2], variance = 8/4 = 2.0, std = sqrt(2)
    closes = pd.Series([2.0, 4.0, 4.0, 6.0, 8.0])
    bb = compute_bollinger_bands(closes, period=4, num_std=2.0)

    # First 3 bars must be NaN
    assert bb["bb_middle"].iloc[:3].isna().all()

    std_idx3 = math.sqrt(2.0)
    expected_mid_3 = 4.0
    expected_up_3 = 4.0 + 2.0 * std_idx3
    expected_lo_3 = 4.0 - 2.0 * std_idx3
    expected_bw_3 = (expected_up_3 - expected_lo_3) / expected_mid_3
    expected_pb_3 = (6.0 - expected_lo_3) / (expected_up_3 - expected_lo_3)

    assert bb["bb_middle"].iloc[3] == pytest.approx(expected_mid_3, rel=1e-12)
    assert bb["bb_upper"].iloc[3] == pytest.approx(expected_up_3, rel=1e-12)
    assert bb["bb_lower"].iloc[3] == pytest.approx(expected_lo_3, rel=1e-12)
    assert bb["bb_bandwidth"].iloc[3] == pytest.approx(expected_bw_3, rel=1e-12)
    assert bb["bb_percent_b"].iloc[3] == pytest.approx(expected_pb_3, rel=1e-12)

    # Bar 4 window [4, 4, 6, 8]: mean = 5.5, deviations = [-1.5, -1.5, +0.5, +2.5]
    # variance = (2.25 + 2.25 + 0.25 + 6.25)/4 = 11/4 = 2.75, std = sqrt(2.75)
    std_idx4 = math.sqrt(2.75)
    assert bb["bb_middle"].iloc[4] == pytest.approx(5.5, rel=1e-12)
    assert bb["bb_upper"].iloc[4] == pytest.approx(5.5 + 2.0 * std_idx4, rel=1e-12)
    assert bb["bb_lower"].iloc[4] == pytest.approx(5.5 - 2.0 * std_idx4, rel=1e-12)


def test_wick_metrics_hand_computable() -> None:
    """Verify upper/lower wick, body, total range, and ratios on exact hand-crafted candles."""
    df = pd.DataFrame(
        [
            # Bullish hammer: open=100, close=102, high=103, low=93 -> range=10, body=2, upper=1, lower=7
            {"timestamp": 0, "open": 100.0, "high": 103.0, "low": 93.0, "close": 102.0, "volume": 10.0},
            # Bearish shooting star: open=102, close=100, high=110, low=99 -> range=11, body=2, upper=8, lower=1
            {"timestamp": 3600, "open": 102.0, "high": 110.0, "low": 99.0, "close": 100.0, "volume": 10.0},
            # Flat zero-range candle: open=high=low=close=100 -> ratios should be 0.0 (no division by zero)
            {"timestamp": 7200, "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 10.0},
            # Doji pin bar: open=close=100, high=101, low=95 -> body=0, range=6, upper=1, lower=5
            {"timestamp": 10800, "open": 100.0, "high": 101.0, "low": 95.0, "close": 100.0, "volume": 10.0},
        ]
    )
    out = compute_candle_metrics(df)

    # Candle 0
    assert out["body"].iloc[0] == pytest.approx(2.0)
    assert out["total_range"].iloc[0] == pytest.approx(10.0)
    assert out["upper_wick"].iloc[0] == pytest.approx(1.0)
    assert out["lower_wick"].iloc[0] == pytest.approx(7.0)
    assert out["upper_wick_ratio"].iloc[0] == pytest.approx(0.10)
    assert out["lower_wick_ratio"].iloc[0] == pytest.approx(0.70)
    assert out["lower_wick_body_ratio"].iloc[0] == pytest.approx(3.5)

    # Candle 1
    assert out["body"].iloc[1] == pytest.approx(2.0)
    assert out["total_range"].iloc[1] == pytest.approx(11.0)
    assert out["upper_wick"].iloc[1] == pytest.approx(8.0)
    assert out["lower_wick"].iloc[1] == pytest.approx(1.0)
    assert out["upper_wick_ratio"].iloc[1] == pytest.approx(8.0 / 11.0)
    assert out["upper_wick_body_ratio"].iloc[1] == pytest.approx(4.0)

    # Candle 2 (flat)
    assert out["upper_wick_ratio"].iloc[2] == 0.0
    assert out["lower_wick_ratio"].iloc[2] == 0.0
    assert out["lower_wick_body_ratio"].iloc[2] == 0.0

    # Candle 3 (doji)
    assert out["body"].iloc[3] == 0.0
    assert out["lower_wick"].iloc[3] == pytest.approx(5.0)
    assert np.isinf(out["lower_wick_body_ratio"].iloc[3])


def test_atr_wilder_hand_computable() -> None:
    """Verify Wilder ATR(3) against manual True Range averaging."""
    df = pd.DataFrame(
        [
            {"open": 10.0, "high": 12.0, "low": 9.0, "close": 11.0},   # TR = 3.0
            {"open": 11.0, "high": 13.0, "low": 10.0, "close": 12.0},  # TR = max(3, 2, 1) = 3.0
            {"open": 12.0, "high": 15.0, "low": 12.0, "close": 14.0},  # TR = max(3, 3, 0) = 3.0 -> ATR[2] = 3.0
            {"open": 14.0, "high": 18.0, "low": 13.0, "close": 17.0},  # TR = max(5, 4, 1) = 5.0 -> ATR[3] = (3*2 + 5)/3 = 11/3
        ]
    )
    atr = compute_atr(df, period=3)
    assert pd.isna(atr.iloc[0])
    assert pd.isna(atr.iloc[1])
    assert atr.iloc[2] == pytest.approx(3.0)
    assert atr.iloc[3] == pytest.approx(11.0 / 3.0)
