"""Command-line entrypoint for btc-xrp-trade-flare."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

import pandas as pd

from src.backtest import export_trades_csv, format_backtest_report, run_full_backtest
from src.config import AppConfig, load_config
from src.data import update_candles_cache
from src.live import run_live_loop
from src.signals import evaluate_signals


def _load_all_data(cfg: AppConfig) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for asset, pair in cfg.data.pairs.items():
        backfill_pair = cfg.data.backfill_pairs.get(asset)
        df_4h = update_candles_cache(
            pair=pair,
            timeframe=cfg.data.context_tf,
            cache_dir=cfg.data.cache_dir,
            min_history_days=cfg.data.min_history_days,
            backfill_pair=backfill_pair,
        )
        df_1h = update_candles_cache(
            pair=pair,
            timeframe=cfg.data.trigger_tf,
            cache_dir=cfg.data.cache_dir,
            min_history_days=cfg.data.min_history_days,
            backfill_pair=backfill_pair,
        )
        frames[asset] = (df_1h, df_4h)
    return frames


def cmd_fetch(cfg: AppConfig) -> int:
    frames = _load_all_data(cfg)
    for asset, (df_1h, df_4h) in frames.items():
        s_1h = datetime.fromtimestamp(int(df_1h["timestamp"].iloc[0]), tz=timezone.utc).strftime("%Y-%m-%d")
        e_1h = datetime.fromtimestamp(int(df_1h["timestamp"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d")
        print(f"{asset}: cached {len(df_1h)} 1h bars ({s_1h} -> {e_1h}), {len(df_4h)} 4h bars")
    return 0


def cmd_check(cfg: AppConfig) -> int:
    frames = _load_all_data(cfg)
    for asset, (df_1h, df_4h) in frames.items():
        sig_df = evaluate_signals(asset, df_1h, df_4h, cfg)
        row = sig_df.iloc[-1]
        close_dt = datetime.fromtimestamp(int(row["timestamp"]) + 3600, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        status = "BUY" if row["alert_buy"] else ("SELL" if row["alert_sell"] else "NO_ALERT")
        print(
            f"{asset:<4} [{close_dt}] | Status: {status:<8} | Close: {row['close']:>10.5g} | "
            f"4h Bias: {str(row['ctx_bias']):<13} | 4h Band: {str(row['ctx_band_state']):<10} | "
            f"4h Squeeze: {bool(row['ctx_squeeze'])} | 1h BB: [{row['bb_lower']:.5g}, {row['bb_middle']:.5g}, {row['bb_upper']:.5g}]"
        )
    return 0


def cmd_backtest(cfg: AppConfig) -> int:
    frames = _load_all_data(cfg)
    for asset, (df_1h, df_4h) in frames.items():
        s_dt = datetime.fromtimestamp(int(df_1h["timestamp"].iloc[0]), tz=timezone.utc).strftime("%Y-%m-%d")
        e_dt = datetime.fromtimestamp(int(df_1h["timestamp"].iloc[-1]), tz=timezone.utc).strftime("%Y-%m-%d")
        print(f"Loaded {asset}: {len(df_1h)} closed 1h bars and {len(df_4h)} closed 4h bars ({s_dt} -> {e_dt})")

    summaries, all_trades = run_full_backtest(frames, cfg)
    csv_path = export_trades_csv(all_trades, cfg.backtest.trades_csv_dir)
    print(format_backtest_report(summaries))
    print(f"Trade log CSV written to: {csv_path}")
    return 0


def cmd_live(cfg: AppConfig, once: bool) -> int:
    run_live_loop(cfg, once=once)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="btc-xrp-trade-flare",
        description="Two-layer BTC & XRP day-trading notification system (4h context + 1h trigger).",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="Fetch and update 18+ months of 4h and 1h Kraken CSV caches.")
    sub.add_parser("check", help="Evaluate the latest closed 1h candle and 4h context for BTC and XRP.")
    sub.add_parser("backtest", help="Run full-history walk-forward backtests (midline & opposite band targets).")

    p_live = sub.add_parser("live", help="Poll Kraken for newly closed 1h candles and emit alerts.")
    p_live.add_argument("--once", action="store_true", help="Run one poll cycle and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "fetch":
        return cmd_fetch(cfg)
    if args.command == "check":
        return cmd_check(cfg)
    if args.command == "backtest":
        return cmd_backtest(cfg)
    if args.command == "live":
        return cmd_live(cfg, once=args.once)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
