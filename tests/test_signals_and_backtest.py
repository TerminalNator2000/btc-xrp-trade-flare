"""Unit tests for 4h->1h zero-lookahead alignment, triggers, cooldown, backtest, and live webhook."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.backtest import backtest_asset
from src.config import AppConfig, load_config
from src.live import poll_once
from src.signals import align_context_to_trigger, apply_cooldown, evaluate_signals


def _make_cfg(tmp_path: Path) -> AppConfig:
    base = load_config("config.yaml")
    # Build modified immutable config pointing caches/logs to tmp_path
    return AppConfig(
        data=type(base.data)(
            pairs=base.data.pairs,
            backfill_pairs=base.data.backfill_pairs,
            context_tf=base.data.context_tf,
            trigger_tf=base.data.trigger_tf,
            cache_dir=tmp_path / "data",
            min_history_days=30,
        ),
        indicators=base.indicators,
        context=base.context,
        trigger=base.trigger,
        backtest=type(base.backtest)(
            initial_capital=10_000.0,
            atr_stop_multiplier=0.25,
            max_hold_hours=48,
            fee_bps=10.0,
            slippage_bps=5.0,
            trades_csv_dir=tmp_path / "reports",
        ),
        live=type(base.live)(
            poll_interval_seconds=60,
            alerts_log_file=tmp_path / "alerts.log",
            state_file=tmp_path / "live_state.json",
        ),
    )


def test_zero_lookahead_4h_alignment() -> None:
    """1h bars during an unclosed 4h bar must only see the prior closed 4h candle."""
    # 4h bars: open 00:00 (closes 04:00), open 04:00 (closes 08:00), open 08:00 (closes 12:00)
    df_4h = pd.DataFrame(
        [
            {"timestamp": 0, "close": 100.0, "sma_50": 95.0, "bb_bandwidth": 0.05, "ctx_bias": "LONG", "ctx_band_state": "midline", "ctx_squeeze": False},
            {"timestamp": 14400, "close": 90.0, "sma_50": 95.0, "bb_bandwidth": 0.05, "ctx_bias": "SHORT/CAUTION", "ctx_band_state": "lower_band", "ctx_squeeze": True},
            {"timestamp": 28800, "close": 110.0, "sma_50": 95.0, "bb_bandwidth": 0.05, "ctx_bias": "LONG", "ctx_band_state": "upper_band", "ctx_squeeze": False},
        ]
    )
    # 1h bars from 07:00 (closes 08:00) to 11:00 (closes 12:00)
    df_1h = pd.DataFrame(
        [
            {"timestamp": 25200, "close": 99.0},  # closes 08:00 -> sees 04:00 4h bar (closes 08:00)
            {"timestamp": 28800, "close": 99.0},  # closes 09:00 -> MUST still see 04:00 4h bar (SHORT/CAUTION), NOT 08:00!
            {"timestamp": 36000, "close": 99.0},  # closes 11:00 -> MUST still see 04:00 4h bar
            {"timestamp": 39600, "close": 99.0},  # closes 12:00 -> now 08:00 4h bar is closed -> sees LONG!
        ]
    )
    aligned = align_context_to_trigger(df_1h, df_4h)
    assert list(aligned["ctx_bias"]) == ["SHORT/CAUTION", "SHORT/CAUTION", "SHORT/CAUTION", "LONG"]


def test_cooldown_suppresses_repeat_same_direction() -> None:
    ts = pd.Series([0, 3600, 7200, 10800, 14400, 18000])  # 0h..5h
    raw_buy = pd.Series([True, True, False, True, True, False])
    raw_sell = pd.Series([False, True, True, False, False, True])

    buy_out, sell_out = apply_cooldown(ts, raw_buy, raw_sell, cooldown_hours=4.0)
    # BUY at 0h fires -> 1h & 3h suppressed -> 4h fires!
    assert list(buy_out) == [True, False, False, False, True, False]
    # SELL at 1h fires -> 2h suppressed -> 5h fires (5h - 1h = 4h)!
    assert list(sell_out) == [False, True, False, False, False, True]


def test_trigger_buy_and_sell_and_backtest_execution(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    # Build 120 4h bars (uptrend so 4h bias == LONG)
    base_ts = 1_700_000_000 - (1_700_000_000 % 14400)
    rows_4h = []
    for k in range(120):
        c = 100.0 + k * 0.2
        rows_4h.append(
            {
                "timestamp": base_ts + k * 14400,
                "open": c - 0.1,
                "high": c + 0.5,
                "low": c - 0.5,
                "close": c,
                "volume": 1000.0,
            }
        )
    df_4h = pd.DataFrame(rows_4h)

    # Build 1h bars overlapping the last part of df_4h
    start_1h = base_ts + 60 * 14400
    rows_1h = []
    for h in range(100):
        rows_1h.append(
            {
                "timestamp": start_1h + h * 3600,
                "open": 115.0,
                "high": 116.0,
                "low": 114.0,
                "close": 115.0,
                "volume": 500.0,
            }
        )
    # Bar 70: Hammer piercing lower band (mean~115, std=0 before -> widen slightly on prior bars first)
    for h in range(50, 70):
        rows_1h[h]["close"] = 114.0 if h % 2 == 0 else 116.0
        rows_1h[h]["open"] = 115.0
        rows_1h[h]["high"] = 116.5
        rows_1h[h]["low"] = 113.5

    # Bar 70: Lower band ~113.0. Pierces low=111.0, close=114.8 (> bb_lower), open=114.6 (body=0.2, range=4.0, lower_wick=3.6 >= 50% range & >= 1.5*body), high vol
    rows_1h[70]["open"] = 114.6
    rows_1h[70]["high"] = 115.0
    rows_1h[70]["low"] = 111.0
    rows_1h[70]["close"] = 114.8
    rows_1h[70]["volume"] = 1500.0

    # Bar 71 (entry at open=114.8) -> rallies to midline (115.0) and opposite band (>117.0)
    rows_1h[71]["open"] = 114.8
    rows_1h[71]["high"] = 118.5
    rows_1h[71]["low"] = 114.5
    rows_1h[71]["close"] = 118.0

    # Bar 80: Shooting star piercing upper band -> SELL signal
    rows_1h[80]["open"] = 115.2
    rows_1h[80]["close"] = 115.0
    rows_1h[80]["high"] = 121.0
    rows_1h[80]["low"] = 114.8
    rows_1h[80]["volume"] = 400.0

    df_1h = pd.DataFrame(rows_1h)
    sig_df = evaluate_signals("BTC", df_1h, df_4h, cfg)

    assert bool(sig_df["alert_buy"].iloc[70]) is True
    assert bool(sig_df["alert_sell"].iloc[80]) is True

    # Backtest midline vs opposite band
    sum_mid, trades_mid, _ = backtest_asset("BTC", sig_df, cfg, target_mode="midline")
    sum_opp, trades_opp, _ = backtest_asset("BTC", sig_df, cfg, target_mode="opposite_band")
    assert sum_mid.trades >= 1
    assert trades_mid[0].exit_reason == "Take-Profit (Midline)"
    assert sum_opp.trades >= 1
    assert trades_opp[0].exit_reason == "Take-Profit (Opposite Band)"
    assert sum_opp.total_return_pct > sum_mid.total_return_pct


def test_live_poll_once_logs_and_posts_webhook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_cfg(tmp_path)
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://example.invalid/webhook")

    # Build mocked 4h and 1h dataframes where the latest closed 1h candle triggers a BUY
    base_ts = 1_700_000_000 - (1_700_000_000 % 14400)
    df_4h = pd.DataFrame(
        [
            {"timestamp": base_ts + k * 14400, "open": 100 + k * 0.2, "high": 101 + k * 0.2, "low": 99 + k * 0.2, "close": 100.5 + k * 0.2, "volume": 1000.0}
            for k in range(110)
        ]
    )
    start_1h = base_ts + 60 * 14400
    rows_1h = [
        {"timestamp": start_1h + h * 3600, "open": 115.0, "high": 116.5, "low": 113.5, "close": 114.0 if h % 2 == 0 else 116.0, "volume": 500.0}
        for h in range(71)
    ]
    rows_1h[-1] = {
        "timestamp": start_1h + 70 * 3600,
        "open": 114.6,
        "high": 115.0,
        "low": 110.5,
        "close": 114.8,
        "volume": 1500.0,
    }
    df_1h = pd.DataFrame(rows_1h)

    def _fake_update(pair: str, timeframe: str, **kwargs) -> pd.DataFrame:
        if pair != "XBTUSD":
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        return df_4h.copy() if timeframe == "4h" else df_1h.copy()

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None

    with patch("src.live.update_candles_cache", side_effect=_fake_update), patch(
        "src.live.requests.post", return_value=mock_resp
    ) as mock_post:
        count = poll_once(cfg)
        assert count == 1
        assert mock_post.called
        assert cfg.live.alerts_log_file.is_file()
        log_text = cfg.live.alerts_log_file.read_text(encoding="utf-8")
        assert "BUY BTC (XBTUSD)" in log_text
