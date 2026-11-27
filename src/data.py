"""Kraken public market data fetcher with local CSV cache and incremental updates."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"
KRAKEN_CHARTS_URL = "https://futures.kraken.com/api/charts/v1/trade"

TIMEFRAME_SECONDS = {
    "1h": 3600,
    "4h": 14400,
}

KRAKEN_OHLC_INTERVALS = {
    "1h": 60,
    "4h": 240,
}

CSV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


class KrakenDataError(RuntimeError):
    """Raised when Kraken API returns an error or invalid data."""


def timeframe_seconds(timeframe: str) -> int:
    tf = timeframe.lower().strip()
    if tf not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Expected one of {list(TIMEFRAME_SECONDS)}")
    return TIMEFRAME_SECONDS[tf]


def _empty_df() -> pd.DataFrame:
    return pd.DataFrame(columns=CSV_COLUMNS)


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return _empty_df()
    out = df[CSV_COLUMNS].copy()
    out["timestamp"] = out["timestamp"].astype("int64")
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = out[col].astype("float64")
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def filter_closed_candles(df: pd.DataFrame, timeframe: str, now_ts: Optional[int] = None) -> pd.DataFrame:
    """Keep only candles whose bar period has completely closed by now_ts."""
    if df.empty:
        return df
    tf_sec = timeframe_seconds(timeframe)
    ref_now = int(time.time()) if now_ts is None else int(now_ts)
    closed = df[df["timestamp"] + tf_sec <= ref_now].copy()
    return closed.reset_index(drop=True)


def fetch_kraken_spot_ohlc(
    pair: str,
    timeframe: str,
    since: Optional[int] = None,
    timeout: float = 20.0,
) -> pd.DataFrame:
    """Fetch OHLCV candles from Kraken public Spot OHLC API (up to 720 recent bars)."""
    tf = timeframe.lower().strip()
    if tf not in KRAKEN_OHLC_INTERVALS:
        raise ValueError(f"Unsupported timeframe for Kraken OHLC: {timeframe}")

    params: dict[str, str | int] = {
        "pair": pair,
        "interval": KRAKEN_OHLC_INTERVALS[tf],
    }
    if since is not None:
        params["since"] = int(since)

    resp = requests.get(KRAKEN_OHLC_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("error"):
        raise KrakenDataError(f"Kraken OHLC API error for {pair}: {payload['error']}")

    result = payload.get("result", {})
    rows = None
    for key, val in result.items():
        if key != "last" and isinstance(val, list):
            rows = val
            break
    if not rows:
        return _empty_df()

    records = [
        {
            "timestamp": int(r[0]),
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[6]),
        }
        for r in rows
    ]
    return _normalize_df(pd.DataFrame(records))


def fetch_kraken_historical_backfill(
    backfill_pair: str,
    timeframe: str,
    from_ts: int,
    to_ts: int,
    timeout: float = 20.0,
) -> pd.DataFrame:
    """Paginate Kraken public Charts v1 API to backfill >720 bars (e.g. 18+ months)."""
    tf = timeframe.lower().strip()
    tf_sec = timeframe_seconds(tf)
    cursor = int(from_ts)
    chunks: list[dict] = []

    while cursor < to_ts:
        url = f"{KRAKEN_CHARTS_URL}/{backfill_pair}/{tf}"
        resp = requests.get(url, params={"from": cursor, "to": int(to_ts)}, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        candles = payload.get("candles", [])
        if not candles:
            break

        for c in candles:
            chunks.append(
                {
                    "timestamp": int(c["time"]) // 1000,
                    "open": float(c["open"]),
                    "high": float(c["high"]),
                    "low": float(c["low"]),
                    "close": float(c["close"]),
                    "volume": float(c["volume"]),
                }
            )

        last_ts = int(candles[-1]["time"]) // 1000
        if not payload.get("more_candles") or last_ts <= cursor:
            break
        cursor = last_ts + tf_sec
        time.sleep(0.15)

    if not chunks:
        return _empty_df()
    return _normalize_df(pd.DataFrame(chunks))


def cache_file_path(cache_dir: Path, pair: str, timeframe: str) -> Path:
    return Path(cache_dir) / f"{pair}_{timeframe.lower()}.csv"


def load_cached_candles(csv_path: Path) -> pd.DataFrame:
    """Load cached OHLCV candles from CSV, returning an empty DataFrame if absent."""
    if not csv_path.is_file():
        return _empty_df()
    df = pd.read_csv(csv_path)
    if df.empty:
        return _empty_df()
    return _normalize_df(df)


def save_cached_candles(df: pd.DataFrame, csv_path: Path) -> None:
    """Persist normalized OHLCV candles to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    _normalize_df(df).to_csv(csv_path, index=False)


def update_candles_cache(
    pair: str,
    timeframe: str,
    cache_dir: Path,
    min_history_days: int = 550,
    backfill_pair: Optional[str] = None,
    now_ts: Optional[int] = None,
) -> pd.DataFrame:
    """Ensure local CSV cache has >= min_history_days and incrementally fetch new closed candles."""
    tf = timeframe.lower().strip()
    tf_sec = timeframe_seconds(tf)
    ref_now = int(time.time()) if now_ts is None else int(now_ts)
    csv_path = cache_file_path(cache_dir, pair, tf)

    cached = filter_closed_candles(load_cached_candles(csv_path), tf, now_ts=ref_now)
    required_start = ref_now - min_history_days * 86400

    # Backfill older history if cache is missing or shorter than min_history_days
    needs_backfill = cached.empty or int(cached["timestamp"].iloc[0]) > (required_start + 7 * 86400)
    frames: list[pd.DataFrame] = []
    if not cached.empty:
        frames.append(cached)

    if needs_backfill and backfill_pair:
        backfill_end = int(cached["timestamp"].iloc[0]) if not cached.empty else ref_now
        hist_df = fetch_kraken_historical_backfill(
            backfill_pair=backfill_pair,
            timeframe=tf,
            from_ts=required_start,
            to_ts=backfill_end,
        )
        hist_df = filter_closed_candles(hist_df, tf, now_ts=ref_now)
        if not hist_df.empty:
            frames.append(hist_df)

    # Incremental update from Kraken Spot OHLC API
    since_ts = int(cached["timestamp"].max()) if not cached.empty else None
    # Note: if backfill ran on a fresh cache, overlay the latest 720 bars from Kraken Spot OHLC
    spot_since = since_ts if not needs_backfill else None
    spot_df = fetch_kraken_spot_ohlc(pair=pair, timeframe=tf, since=spot_since)
    spot_df = filter_closed_candles(spot_df, tf, now_ts=ref_now)
    if not spot_df.empty:
        frames.append(spot_df)

    if not frames:
        return _empty_df()

    combined = _normalize_df(pd.concat(frames, ignore_index=True))
    combined = filter_closed_candles(combined, tf, now_ts=ref_now)
    save_cached_candles(combined, csv_path)
    return combined
