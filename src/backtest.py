"""Long-only walk-forward backtester for btc-xrp-trade-flare."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.config import AppConfig
from src.signals import evaluate_signals

TargetMode = Literal["midline", "opposite_band"]


@dataclass(frozen=True)
class TradeRecord:
    asset: str
    target_mode: str
    signal_time: str
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    exit_reason: str
    pnl_usd: float
    return_pct: float


@dataclass(frozen=True)
class AssetSummary:
    asset: str
    target_mode: str
    trades: int
    win_rate_pct: float
    avg_win_pct: float
    avg_loss_pct: float
    avg_win_usd: float
    avg_loss_usd: float
    expectancy_usd: float
    expectancy_pct: float
    profit_factor: float
    max_drawdown_pct: float
    total_return_pct: float
    final_capital: float


def _iso_utc(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _compute_max_drawdown_pct(equity_values: list[float]) -> float:
    if not equity_values:
        return 0.0
    peak = equity_values[0]
    max_dd = 0.0
    for eq in equity_values:
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = ((peak - eq) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd
    return max_dd


def _summarize_trades(
    asset: str,
    target_mode: str,
    trades: list[TradeRecord],
    equity_curve: list[float],
    initial_capital: float,
    final_capital: float,
) -> AssetSummary:
    n = len(trades)
    wins = [t for t in trades if t.pnl_usd > 0]
    losses = [t for t in trades if t.pnl_usd <= 0]

    win_rate = (len(wins) / n * 100.0) if n > 0 else 0.0
    avg_win_pct = float(np.mean([t.return_pct for t in wins])) if wins else 0.0
    avg_loss_pct = float(np.mean([t.return_pct for t in losses])) if losses else 0.0
    avg_win_usd = float(np.mean([t.pnl_usd for t in wins])) if wins else 0.0
    avg_loss_usd = float(np.mean([t.pnl_usd for t in losses])) if losses else 0.0
    expectancy_usd = float(np.mean([t.pnl_usd for t in trades])) if n > 0 else 0.0
    expectancy_pct = float(np.mean([t.return_pct for t in trades])) if n > 0 else 0.0

    gross_profit = sum(t.pnl_usd for t in wins)
    gross_loss = abs(sum(t.pnl_usd for t in losses))
    if gross_loss > 1e-9:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else 0.0

    total_return_pct = ((final_capital - initial_capital) / initial_capital) * 100.0
    max_dd = _compute_max_drawdown_pct(equity_curve)

    return AssetSummary(
        asset=asset,
        target_mode=target_mode,
        trades=n,
        win_rate_pct=win_rate,
        avg_win_pct=avg_win_pct,
        avg_loss_pct=avg_loss_pct,
        avg_win_usd=avg_win_usd,
        avg_loss_usd=avg_loss_usd,
        expectancy_usd=expectancy_usd,
        expectancy_pct=expectancy_pct,
        profit_factor=profit_factor,
        max_drawdown_pct=max_dd,
        total_return_pct=total_return_pct,
        final_capital=final_capital,
    )


def backtest_asset(
    asset: str,
    signals_df: pd.DataFrame,
    cfg: AppConfig,
    target_mode: TargetMode,
    initial_capital: float | None = None,
) -> tuple[AssetSummary, list[TradeRecord], pd.Series]:
    """Run long-only backtest on evaluated 1h signal DataFrame for one asset and target mode."""
    bt = cfg.backtest
    cap = bt.initial_capital if initial_capital is None else float(initial_capital)
    fee_rate = bt.fee_bps / 10_000.0
    slip_rate = bt.slippage_bps / 10_000.0
    target_col = "bb_middle" if target_mode == "midline" else "bb_upper"

    df = signals_df.reset_index(drop=True)
    n = len(df)
    equity_curve: list[float] = []
    timestamps: list[int] = []
    trades: list[TradeRecord] = []

    in_pos = False
    entry_idx = -1
    entry_ts = 0
    signal_ts = 0
    entry_fill = 0.0
    entry_cap = 0.0
    qty = 0.0
    stop_loss = 0.0

    ts_arr = df["timestamp"].to_numpy(dtype="int64")
    open_arr = df["open"].to_numpy(dtype="float64")
    high_arr = df["high"].to_numpy(dtype="float64")
    low_arr = df["low"].to_numpy(dtype="float64")
    close_arr = df["close"].to_numpy(dtype="float64")
    atr_arr = df["atr"].to_numpy(dtype="float64")
    target_arr = df[target_col].to_numpy(dtype="float64")
    buy_arr = df["alert_buy"].to_numpy(dtype=bool)

    pending_signal_idx: int | None = None

    for i in range(n):
        bar_ts = int(ts_arr[i])
        bar_open = float(open_arr[i])
        bar_high = float(high_arr[i])
        bar_low = float(low_arr[i])
        bar_close = float(close_arr[i])

        # Open trade on this bar's open if previous bar confirmed a BUY alert
        if not in_pos and pending_signal_idx is not None:
            sig_i = pending_signal_idx
            pending_signal_idx = None
            stop_loss = float(low_arr[sig_i]) - bt.atr_stop_multiplier * float(atr_arr[sig_i])
            entry_fill = bar_open * (1.0 + slip_rate)
            entry_cap = cap
            entry_notional = entry_cap / (1.0 + fee_rate)
            qty = entry_notional / entry_fill
            cap = 0.0
            in_pos = True
            entry_idx = i
            entry_ts = bar_ts
            signal_ts = int(ts_arr[sig_i])

        # Check exits if in position
        if in_pos:
            # Causal target: prior closed bar's midline/upper band (known before bar i opens)
            causal_target = float(target_arr[i - 1])
            hold_hours = (bar_ts + 3600 - entry_ts) // 3600

            raw_exit: float | None = None
            exit_reason: str | None = None

            # Conservative intrabar priority: Stop-Loss -> Take-Profit -> Max Hold
            if bar_open <= stop_loss:
                raw_exit = bar_open
                exit_reason = "Stop-Loss"
            elif bar_low <= stop_loss:
                raw_exit = stop_loss
                exit_reason = "Stop-Loss"
            elif np.isfinite(causal_target) and bar_open >= causal_target:
                raw_exit = bar_open
                exit_reason = "Take-Profit (Midline)" if target_mode == "midline" else "Take-Profit (Opposite Band)"
            elif np.isfinite(causal_target) and bar_high >= causal_target:
                raw_exit = causal_target
                exit_reason = "Take-Profit (Midline)" if target_mode == "midline" else "Take-Profit (Opposite Band)"
            elif hold_hours >= bt.max_hold_hours:
                raw_exit = bar_close
                exit_reason = f"Max Hold ({bt.max_hold_hours}h)"

            if raw_exit is not None and exit_reason is not None:
                exit_fill = raw_exit * (1.0 - slip_rate)
                gross_proceeds = qty * exit_fill
                exit_fee = gross_proceeds * fee_rate
                cap = gross_proceeds - exit_fee
                pnl_usd = cap - entry_cap
                ret_pct = (pnl_usd / entry_cap) * 100.0

                trades.append(
                    TradeRecord(
                        asset=asset.upper(),
                        target_mode=target_mode,
                        signal_time=_iso_utc(signal_ts),
                        entry_time=_iso_utc(entry_ts),
                        entry_price=entry_fill,
                        exit_time=_iso_utc(bar_ts + 3600),
                        exit_price=exit_fill,
                        exit_reason=exit_reason,
                        pnl_usd=pnl_usd,
                        return_pct=ret_pct,
                    )
                )
                in_pos = False
                qty = 0.0

        # Schedule entry for next 1h bar open if flat and current closed bar fired BUY alert
        if not in_pos and buy_arr[i] and (i + 1) < n:
            pending_signal_idx = i

        eq = cap if not in_pos else qty * bar_close * (1.0 - slip_rate) * (1.0 - fee_rate)
        equity_curve.append(eq)
        timestamps.append(bar_ts)

    # Close any remaining open position at the final closed bar
    if in_pos and n > 0:
        last_close = float(close_arr[-1])
        exit_fill = last_close * (1.0 - slip_rate)
        gross_proceeds = qty * exit_fill
        exit_fee = gross_proceeds * fee_rate
        cap = gross_proceeds - exit_fee
        pnl_usd = cap - entry_cap
        ret_pct = (pnl_usd / entry_cap) * 100.0
        trades.append(
            TradeRecord(
                asset=asset.upper(),
                target_mode=target_mode,
                signal_time=_iso_utc(signal_ts),
                entry_time=_iso_utc(entry_ts),
                entry_price=entry_fill,
                exit_time=_iso_utc(int(ts_arr[-1]) + 3600),
                exit_price=exit_fill,
                exit_reason="End of History",
                pnl_usd=pnl_usd,
                return_pct=ret_pct,
            )
        )
        equity_curve[-1] = cap

    eq_series = pd.Series(equity_curve, index=pd.Index(timestamps, name="timestamp"))
    summary = _summarize_trades(
        asset=asset.upper(),
        target_mode=target_mode,
        trades=trades,
        equity_curve=equity_curve,
        initial_capital=bt.initial_capital if initial_capital is None else float(initial_capital),
        final_capital=cap,
    )
    return summary, trades, eq_series


def run_full_backtest(
    asset_frames: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    cfg: AppConfig,
) -> tuple[dict[TargetMode, dict[str, AssetSummary]], list[TradeRecord]]:
    """Run backtests for both target modes (midline & opposite_band) across all assets and combined."""
    summaries: dict[TargetMode, dict[str, AssetSummary]] = {}
    all_trades: list[TradeRecord] = []

    evaluated: dict[str, pd.DataFrame] = {
        asset: evaluate_signals(asset, df_1h, df_4h, cfg)
        for asset, (df_1h, df_4h) in asset_frames.items()
    }

    per_asset_initial = cfg.backtest.initial_capital / max(len(evaluated), 1)

    for mode in ("midline", "opposite_band"):
        mode_summaries: dict[str, AssetSummary] = {}
        mode_trades: list[TradeRecord] = []
        mode_equities: list[pd.Series] = []

        for asset, sig_df in evaluated.items():
            # Per-asset report scaled to full initial_capital for clean per-asset comparison
            summary, trades, _ = backtest_asset(asset, sig_df, cfg, target_mode=mode, initial_capital=cfg.backtest.initial_capital)
            mode_summaries[asset] = summary

            # Equal-weight slice for combined portfolio equity curve
            _, sliced_trades, eq_slice = backtest_asset(
                asset, sig_df, cfg, target_mode=mode, initial_capital=per_asset_initial
            )
            mode_trades.extend(sliced_trades)
            mode_equities.append(eq_slice.rename(asset))

        # Combined portfolio equity curve (equal-weight across assets)
        combined_df = pd.concat(mode_equities, axis=1).sort_index().ffill().bfill()
        combined_eq = combined_df.sum(axis=1).tolist()
        combined_final = combined_eq[-1] if combined_eq else cfg.backtest.initial_capital
        mode_trades_sorted = sorted(mode_trades, key=lambda t: t.entry_time)

        mode_summaries["COMBINED"] = _summarize_trades(
            asset="COMBINED",
            target_mode=mode,
            trades=mode_trades_sorted,
            equity_curve=combined_eq,
            initial_capital=cfg.backtest.initial_capital,
            final_capital=combined_final,
        )
        summaries[mode] = mode_summaries
        all_trades.extend(mode_trades_sorted)

    return summaries, all_trades


def export_trades_csv(trades: list[TradeRecord], out_dir: Path) -> Path:
    """Export all simulated trades to CSV and return the path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "trades_all.csv"
    rows = [
        {
            "asset": t.asset,
            "target_mode": t.target_mode,
            "signal_time": t.signal_time,
            "entry_time": t.entry_time,
            "entry_price": round(t.entry_price, 6),
            "exit_time": t.exit_time,
            "exit_price": round(t.exit_price, 6),
            "exit_reason": t.exit_reason,
            "pnl_usd": round(t.pnl_usd, 2),
            "return_pct": round(t.return_pct, 4),
        }
        for t in trades
    ]
    pd.DataFrame(rows).to_csv(out_path, index=False)
    for mode in ("midline", "opposite_band"):
        mode_rows = [r for r in rows if r["target_mode"] == mode]
        pd.DataFrame(mode_rows).to_csv(out_dir / f"trades_{mode}.csv", index=False)
    return out_path


def format_backtest_report(summaries: dict[TargetMode, dict[str, AssetSummary]]) -> str:
    """Format a readable multi-mode backtest summary report."""
    lines: list[str] = []
    for mode, by_asset in summaries.items():
        title = "TARGET MODE: 1H MIDLINE (Take Profit)" if mode == "midline" else "TARGET MODE: 1H OPPOSITE BAND (Extended Target)"
        lines.append("=" * 84)
        lines.append(title)
        lines.append("-" * 84)
        for key, s in by_asset.items():
            pf = f"{s.profit_factor:.2f}" if np.isfinite(s.profit_factor) else "INF"
            lines.append(
                f"{key:<8} | Trades: {s.trades:>3} | Win Rate: {s.win_rate_pct:>5.1f}% | "
                f"Avg Win: {s.avg_win_pct:>+6.2f}% | Avg Loss: {s.avg_loss_pct:>+6.2f}% | "
                f"Exp: {s.expectancy_pct:>+5.2f}% (${s.expectancy_usd:>+7.2f}) | "
                f"PF: {pf:>5} | MaxDD: {s.max_drawdown_pct:>5.2f}% | Return: {s.total_return_pct:>+6.2f}%"
            )
    lines.append("=" * 84)
    return "\n".join(lines)
