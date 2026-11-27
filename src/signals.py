"""Two-layer signal engine: 4h market context + 1h trigger alerts with cooldown."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.data import timeframe_seconds
from src.indicators import add_indicators


def compute_4h_context(df_4h: pd.DataFrame, cfg: AppConfig) -> pd.DataFrame:
    """Compute 4-hour context bias, Bollinger band state, and squeeze flag."""
    ctx = add_indicators(df_4h, cfg.indicators)

    # Bias: LONG when 4h close > 4h SMA50, SHORT/CAUTION when below (or equal)
    ctx["ctx_bias"] = np.where(
        ctx["sma_50"].isna(),
        None,
        np.where(ctx["close"] > ctx["sma_50"], "LONG", "SHORT/CAUTION"),
    )

    # Band state: upper_band / lower_band / midline
    pb = ctx["bb_percent_b"]
    ctx["ctx_band_state"] = np.where(
        pb.isna(),
        None,
        np.where(
            (ctx["close"] >= ctx["bb_upper"]) | (pb >= cfg.context.upper_band_pct_b),
            "upper_band",
            np.where(
                (ctx["close"] <= ctx["bb_lower"]) | (pb <= cfg.context.lower_band_pct_b),
                "lower_band",
                "midline",
            ),
        ),
    )

    # Squeeze flag: 4h bandwidth in lowest Nth percentile of last squeeze_lookback 4h bars
    lookback = cfg.context.squeeze_lookback
    q = cfg.context.squeeze_percentile / 100.0
    bw_threshold = ctx["bb_bandwidth"].rolling(window=lookback, min_periods=lookback).quantile(q)
    ctx["ctx_squeeze"] = (ctx["bb_bandwidth"].notna()) & (bw_threshold.notna()) & (ctx["bb_bandwidth"] <= bw_threshold)
    return ctx


def align_context_to_trigger(
    df_1h: pd.DataFrame,
    df_4h_ctx: pd.DataFrame,
    trigger_tf: str = "1h",
    context_tf: str = "4h",
) -> pd.DataFrame:
    """Attach the latest strictly closed 4h context row to each closed 1h candle."""
    trig_sec = timeframe_seconds(trigger_tf)
    ctx_sec = timeframe_seconds(context_tf)

    left = df_1h.copy()
    left["_close_time"] = left["timestamp"] + trig_sec
    left = left.sort_values("_close_time").reset_index(drop=True)

    right = df_4h_ctx[["timestamp", "close", "sma_50", "bb_bandwidth", "ctx_bias", "ctx_band_state", "ctx_squeeze"]].copy()
    right = right.rename(
        columns={
            "timestamp": "ctx_timestamp",
            "close": "ctx_close",
            "sma_50": "ctx_sma_50",
            "bb_bandwidth": "ctx_bb_bandwidth",
        }
    )
    right["_close_time"] = right["ctx_timestamp"] + ctx_sec
    right = right.sort_values("_close_time").reset_index(drop=True)

    merged = pd.merge_asof(left, right, on="_close_time", direction="backward")
    merged = merged.drop(columns=["_close_time"])
    return merged


def apply_cooldown(
    timestamps: pd.Series,
    raw_buy: pd.Series,
    raw_sell: pd.Series,
    cooldown_hours: float,
    initial_last_buy_ts: int | None = None,
    initial_last_sell_ts: int | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Suppress repeat alerts for the same asset and direction within cooldown_hours."""
    cooldown_sec = int(cooldown_hours * 3600)
    last_buy_ts = initial_last_buy_ts
    last_sell_ts = initial_last_sell_ts

    out_buy = np.zeros(len(timestamps), dtype=bool)
    out_sell = np.zeros(len(timestamps), dtype=bool)

    ts_arr = timestamps.to_numpy(dtype="int64")
    buy_arr = raw_buy.to_numpy(dtype=bool)
    sell_arr = raw_sell.to_numpy(dtype=bool)

    for i in range(len(ts_arr)):
        ts = int(ts_arr[i])
        if buy_arr[i]:
            if last_buy_ts is None or (ts - last_buy_ts) >= cooldown_sec:
                out_buy[i] = True
                last_buy_ts = ts
        if sell_arr[i]:
            if last_sell_ts is None or (ts - last_sell_ts) >= cooldown_sec:
                out_sell[i] = True
                last_sell_ts = ts

    return pd.Series(out_buy, index=timestamps.index), pd.Series(out_sell, index=timestamps.index)


def evaluate_signals(
    asset: str,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    cfg: AppConfig,
    initial_last_buy_ts: int | None = None,
    initial_last_sell_ts: int | None = None,
) -> pd.DataFrame:
    """Evaluate 4h context + 1h trigger rules on closed candles (shared by backtest and live)."""
    ctx_4h = compute_4h_context(df_4h, cfg)
    trig_1h = add_indicators(df_1h, cfg.indicators)
    df = align_context_to_trigger(
        trig_1h,
        ctx_4h,
        trigger_tf=cfg.data.trigger_tf,
        context_tf=cfg.data.context_tf,
    )
    df["asset"] = asset.upper()

    t = cfg.trigger
    ready_buy = df["bb_lower"].notna() & df["vol_sma"].notna() & df["atr"].notna() & df["ctx_bias"].notna()
    vol_ok_buy = (df["volume"] >= df["vol_sma"]) if t.buy_require_volume_above_avg else True

    raw_buy = (
        ready_buy
        & (df["low"] <= df["bb_lower"])
        & (df["close"] > df["bb_lower"])
        & (df["lower_wick_ratio"] >= t.min_wick_range_ratio)
        & (df["lower_wick"] >= t.min_wick_body_ratio * df["body"])
        & vol_ok_buy
        & (df["ctx_bias"] != "SHORT/CAUTION")
    )

    ready_sell = df["bb_upper"].notna() & df["atr"].notna() & (
        df["vol_sma"].notna() if t.sell_require_volume_above_avg else True
    )
    vol_ok_sell = (df["volume"] >= df["vol_sma"]) if t.sell_require_volume_above_avg else True

    raw_sell = (
        ready_sell
        & (df["high"] >= df["bb_upper"])
        & (df["close"] < df["bb_upper"])
        & (df["upper_wick_ratio"] >= t.min_wick_range_ratio)
        & (df["upper_wick"] >= t.min_wick_body_ratio * df["body"])
        & vol_ok_sell
    )

    df["raw_buy"] = raw_buy.fillna(False)
    df["raw_sell"] = raw_sell.fillna(False)

    alert_buy, alert_sell = apply_cooldown(
        timestamps=df["timestamp"],
        raw_buy=df["raw_buy"],
        raw_sell=df["raw_sell"],
        cooldown_hours=t.cooldown_hours,
        initial_last_buy_ts=initial_last_buy_ts,
        initial_last_sell_ts=initial_last_sell_ts,
    )
    df["alert_buy"] = alert_buy
    df["alert_sell"] = alert_sell
    return df
