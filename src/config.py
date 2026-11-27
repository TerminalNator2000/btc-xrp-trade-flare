"""Configuration loader for btc-xrp-trade-flare."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import yaml


@dataclass(frozen=True)
class DataConfig:
    pairs: Dict[str, str]
    backfill_pairs: Dict[str, str]
    context_tf: str
    trigger_tf: str
    cache_dir: Path
    min_history_days: int


@dataclass(frozen=True)
class IndicatorConfig:
    bb_period: int
    bb_std: float
    sma_period: int
    atr_period: int
    volume_period: int


@dataclass(frozen=True)
class ContextConfig:
    squeeze_lookback: int
    squeeze_percentile: float
    upper_band_pct_b: float
    lower_band_pct_b: float


@dataclass(frozen=True)
class TriggerConfig:
    min_wick_range_ratio: float
    min_wick_body_ratio: float
    buy_require_volume_above_avg: bool
    sell_require_volume_above_avg: bool
    cooldown_hours: float


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float
    atr_stop_multiplier: float
    max_hold_hours: int
    fee_bps: float
    slippage_bps: float
    trades_csv_dir: Path


@dataclass(frozen=True)
class LiveConfig:
    poll_interval_seconds: int
    alerts_log_file: Path
    state_file: Path


@dataclass(frozen=True)
class AppConfig:
    data: DataConfig
    indicators: IndicatorConfig
    context: ContextConfig
    trigger: TriggerConfig
    backtest: BacktestConfig
    live: LiveConfig


def load_config(path: Path | str = "config.yaml") -> AppConfig:
    """Load and validate application configuration from config.yaml."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    d = raw["data"]
    ind = raw["indicators"]
    ctx = raw["context"]
    trg = raw["trigger"]
    bt = raw["backtest"]
    lv = raw["live"]

    return AppConfig(
        data=DataConfig(
            pairs={k.upper(): str(v) for k, v in d["pairs"].items()},
            backfill_pairs={k.upper(): str(v) for k, v in d.get("backfill_pairs", {}).items()},
            context_tf=str(d["timeframes"]["context"]),
            trigger_tf=str(d["timeframes"]["trigger"]),
            cache_dir=Path(d["cache_dir"]),
            min_history_days=int(d["min_history_days"]),
        ),
        indicators=IndicatorConfig(
            bb_period=int(ind["bb_period"]),
            bb_std=float(ind["bb_std"]),
            sma_period=int(ind["sma_period"]),
            atr_period=int(ind["atr_period"]),
            volume_period=int(ind["volume_period"]),
        ),
        context=ContextConfig(
            squeeze_lookback=int(ctx["squeeze_lookback"]),
            squeeze_percentile=float(ctx["squeeze_percentile"]),
            upper_band_pct_b=float(ctx["upper_band_pct_b"]),
            lower_band_pct_b=float(ctx["lower_band_pct_b"]),
        ),
        trigger=TriggerConfig(
            min_wick_range_ratio=float(trg["min_wick_range_ratio"]),
            min_wick_body_ratio=float(trg["min_wick_body_ratio"]),
            buy_require_volume_above_avg=bool(trg["buy_require_volume_above_avg"]),
            sell_require_volume_above_avg=bool(trg["sell_require_volume_above_avg"]),
            cooldown_hours=float(trg["cooldown_hours"]),
        ),
        backtest=BacktestConfig(
            initial_capital=float(bt["initial_capital"]),
            atr_stop_multiplier=float(bt["atr_stop_multiplier"]),
            max_hold_hours=int(bt["max_hold_hours"]),
            fee_bps=float(bt["fee_bps"]),
            slippage_bps=float(bt["slippage_bps"]),
            trades_csv_dir=Path(bt["trades_csv_dir"]),
        ),
        live=LiveConfig(
            poll_interval_seconds=int(lv["poll_interval_seconds"]),
            alerts_log_file=Path(lv["alerts_log_file"]),
            state_file=Path(lv["state_file"]),
        ),
    )
