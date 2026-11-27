"""Live polling and alerting loop using identical context + trigger signal code."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests

from src.config import AppConfig
from src.data import KrakenDataError, update_candles_cache
from src.signals import evaluate_signals


def _load_state(state_file: Path) -> dict:
    if not state_file.is_file():
        return {"last_evaluated_ts": {}, "last_alert_ts": {}}
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("last_evaluated_ts", {})
            data.setdefault("last_alert_ts", {})
            return data
    except json.JSONDecodeError:
        pass
    return {"last_evaluated_ts": {}, "last_alert_ts": {}}


def _save_state(state_file: Path, state: dict) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _emit_alert(payload: dict, cfg: AppConfig, webhook_url: Optional[str]) -> None:
    line = (
        f"[{payload['signal_time']}] {payload['direction']} {payload['asset']} ({payload['pair']}) "
        f"@ {payload['close']:.5g} | 4h_bias={payload['context_bias']} "
        f"band={payload['context_band_state']} squeeze={payload['context_squeeze']} | "
        f"BB[{payload['bb_lower']:.5g}, {payload['bb_middle']:.5g}, {payload['bb_upper']:.5g}]"
    )
    if payload.get("stop_loss_ref") is not None:
        line += f" | SL_ref={payload['stop_loss_ref']:.5g}"

    print(line, flush=True)
    cfg.live.alerts_log_file.parent.mkdir(parents=True, exist_ok=True)
    with cfg.live.alerts_log_file.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")

    if webhook_url:
        try:
            resp = requests.post(webhook_url, json=payload, timeout=10.0)
            resp.raise_for_status()
        except requests.RequestException as exc:
            err_line = f"[WEBHOOK_ERROR] Failed POST to ALERT_WEBHOOK_URL: {exc}"
            print(err_line, flush=True)
            with cfg.live.alerts_log_file.open("a", encoding="utf-8") as handle:
                handle.write(err_line + "\n")


def poll_once(cfg: AppConfig, now_ts: Optional[int] = None) -> int:
    """Refresh closed 4h/1h caches incrementally, evaluate signals, and emit alerts for new 1h bars."""
    state = _load_state(cfg.live.state_file)
    webhook_url = os.environ.get("ALERT_WEBHOOK_URL", "").strip() or None
    alerts_emitted = 0

    for asset, pair in cfg.data.pairs.items():
        backfill_pair = cfg.data.backfill_pairs.get(asset)
        df_4h = update_candles_cache(
            pair=pair,
            timeframe=cfg.data.context_tf,
            cache_dir=cfg.data.cache_dir,
            min_history_days=cfg.data.min_history_days,
            backfill_pair=backfill_pair,
            now_ts=now_ts,
        )
        df_1h = update_candles_cache(
            pair=pair,
            timeframe=cfg.data.trigger_tf,
            cache_dir=cfg.data.cache_dir,
            min_history_days=cfg.data.min_history_days,
            backfill_pair=backfill_pair,
            now_ts=now_ts,
        )
        if df_1h.empty or df_4h.empty:
            continue

        last_buy = state["last_alert_ts"].get(f"{asset}:BUY")
        last_sell = state["last_alert_ts"].get(f"{asset}:SELL")
        sig_df = evaluate_signals(
            asset=asset,
            df_1h=df_1h,
            df_4h=df_4h,
            cfg=cfg,
            initial_last_buy_ts=int(last_buy) if last_buy is not None else None,
            initial_last_sell_ts=int(last_sell) if last_sell is not None else None,
        )

        last_eval_ts = state["last_evaluated_ts"].get(asset)
        if last_eval_ts is None:
            # First live boot: evaluate only the latest closed 1h candle
            new_rows = sig_df.tail(1)
        else:
            new_rows = sig_df[sig_df["timestamp"] > int(last_eval_ts)]

        for _, row in new_rows.iterrows():
            ts = int(row["timestamp"])
            sig_time = datetime.fromtimestamp(ts + 3600, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

            for direction, flag_col in (("BUY", "alert_buy"), ("SELL", "alert_sell")):
                if bool(row[flag_col]):
                    sl_ref = (
                        float(row["low"]) - cfg.backtest.atr_stop_multiplier * float(row["atr"])
                        if direction == "BUY"
                        else None
                    )
                    payload = {
                        "asset": asset,
                        "pair": pair,
                        "direction": direction,
                        "signal_time": sig_time,
                        "candle_timestamp": ts,
                        "close": float(row["close"]),
                        "low": float(row["low"]),
                        "high": float(row["high"]),
                        "volume": float(row["volume"]),
                        "bb_lower": float(row["bb_lower"]),
                        "bb_middle": float(row["bb_middle"]),
                        "bb_upper": float(row["bb_upper"]),
                        "atr_14": float(row["atr"]),
                        "context_bias": row["ctx_bias"],
                        "context_band_state": row["ctx_band_state"],
                        "context_squeeze": bool(row["ctx_squeeze"]),
                        "stop_loss_ref": sl_ref,
                    }
                    _emit_alert(payload, cfg, webhook_url)
                    state["last_alert_ts"][f"{asset}:{direction}"] = ts
                    alerts_emitted += 1

        state["last_evaluated_ts"][asset] = int(sig_df["timestamp"].iloc[-1])

    _save_state(cfg.live.state_file, state)
    return alerts_emitted


def run_live_loop(cfg: AppConfig, once: bool = False) -> None:
    """Continuously poll Kraken for newly closed 1h candles and emit alerts."""
    print(
        f"btc-xrp-trade-flare live monitor started "
        f"(pairs={list(cfg.data.pairs.values())}, poll={cfg.live.poll_interval_seconds}s)",
        flush=True,
    )
    try:
        while True:
            try:
                poll_once(cfg)
            except (KrakenDataError, requests.RequestException) as exc:
                print(f"[DATA_ERROR] {exc}", flush=True)
            if once:
                break
            time.sleep(cfg.live.poll_interval_seconds)
    except KeyboardInterrupt:
        print("\nLive monitor stopped.", flush=True)
