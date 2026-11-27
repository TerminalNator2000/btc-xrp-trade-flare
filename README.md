<img width="2736" height="912" alt="trade flare" src="https://github.com/user-attachments/assets/de6ae510-3d6d-42b9-ae90-a3b477f58a3f" />


# btc-xrp-trade-flare

A Python 3.11+ two-layer day-trading notification system for **BTC** (`XBTUSD`) and **XRP** (`XRPUSD`). It never places orders — it only detects setups and emits buy/sell alerts.

- **Context Layer (4h)**: Computes trend bias (`close > SMA50` → `LONG`, otherwise `SHORT/CAUTION`), Bollinger Band state (`upper_band` / `lower_band` / `midline`), and volatility squeeze (`bandwidth` in the lowest 20th percentile of the last 100 4h bars).
- **Trigger Layer (1h)**: Fires `BUY` / `SELL` alerts on closed 1h candles using Bollinger Band pierces, rejection wick ratios (`>= 50%` of range and `>= 1.5x` body), 20-period volume confirmation, 4h context alignment, and a 4-hour per-asset/direction cooldown.
- **Zero Lookahead**: All indicators and 4h-to-1h alignments use strictly closed candles. Backtesting and live mode execute the identical `evaluate_signals()` code.

## Setup

```powershell
cd btc-xrp-trade-flare
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the Backtest

```powershell
# Fetches/caches >= 18 months of 4h & 1h Kraken candles into data/ and runs both target modes
python -m src.cli backtest
```

Outputs:
- Console summary per asset (`BTC`, `XRP`) and `COMBINED` for both **Midline Take-Profit** and **Opposite Band Extended Target**.
- Trade logs exported to `reports/trades_all.csv`, `reports/trades_midline.csv`, and `reports/trades_opposite_band.csv`.

## Run Live Alerting Mode

```powershell
# Optional: set webhook URL in your shell environment (never hardcoded)
$env:ALERT_WEBHOOK_URL = "https://your-webhook-endpoint.example/hook"

# Check latest closed candles once
python -m src.cli check

# Continuous 1h candle polling loop (logs to alerts.log, prints to console, POSTs JSON to ALERT_WEBHOOK_URL)
python -m src.cli live
```

## Tuning `config.yaml`

All thresholds live in `config.yaml`:
- `indicators`: `bb_period` (`20`), `bb_std` (`2.0`), `sma_period` (`50`), `atr_period` (`14`), `volume_period` (`20`).
- `context`: `squeeze_lookback` (`100`), `squeeze_percentile` (`20.0`), `upper_band_pct_b` (`0.85`), `lower_band_pct_b` (`0.15`).
- `trigger`: `min_wick_range_ratio` (`0.50`), `min_wick_body_ratio` (`1.50`), `buy_require_volume_above_avg` (`true`), `sell_require_volume_above_avg` (`false`), `cooldown_hours` (`4.0`).
- `backtest`: `atr_stop_multiplier` (`0.25`), `max_hold_hours` (`48`), `fee_bps` (`10.0`), `slippage_bps` (`5.0`).
- `live`: `poll_interval_seconds` (`60`), `alerts_log_file` (`alerts.log`), `state_file` (`live_state.json`).

## Run Unit Tests

```powershell
pytest -v
```

## Backtest Findings — v1 Audit (2026-11-27)

The v1 strategy was backtested on 18 months of Kraken data (2025-05-26 → 2026-11-27, $10,000 starting capital, long-only, 10 bps fee + 5 bps slippage per side). All 7 unit tests pass, and the engine is verified zero-lookahead: closed candles only, 4h context aligned to 1h by candle close times, entries at the next bar's open, stop-loss checked before take-profit intrabar. **The machine is honest. The v1 strategy, as designed, loses money:**

| Target | Asset | Trades | Win Rate | Expectancy/Trade | Profit Factor | Max Drawdown | Return |
|---|---|---|---|---|---|---|---|
| Midline | BTC | 53 | 28.3% | −0.48% | 0.09 | 22.9% | −22.6% |
| Midline | XRP | 42 | 35.7% | −0.46% | 0.30 | 18.1% | −17.6% |
| Midline | Combined | 95 | 31.6% | −0.47% | 0.19 | 20.5% | −20.1% |
| Opposite band | BTC | 52 | 34.6% | −0.48% | 0.25 | 22.7% | −22.1% |
| Opposite band | XRP | 40 | 35.0% | −0.53% | 0.44 | 22.0% | −19.5% |
| Opposite band | Combined | 92 | 34.8% | −0.50% | 0.35 | 22.2% | −20.8% |

### Diagnosis

- **Inverted reward:risk.** Taking profit at the 1h midline caps winners next to the entry (average BTC win +0.16%) while the stop (signal low − 0.25 × ATR) sits much further away (average loss −0.73%). The strategy would need a ~80% win rate to break even; it gets ~30%.
- **Fees eat the wins.** Round-trip cost is ~0.30%. The average winning trade moved only 0.78% gross, so costs consumed ~40% of every win. 8 of 62 winning trades moved less than the round-trip cost itself, and 36 of 187 trades never moved 0.30% in either direction. Estimated total cost drag across all trades: ~$5,610 at $10K sizing, against a net result of −$4,092 — before costs, the signals were roughly break-even; the cost structure buried them.
- **Failed rejections dominate.** Roughly two of three lower-band wick rejections kept falling — band-walking in choppy/downtrend conditions that the 4h bias filter (close vs. SMA50) does not exclude.

### Known data caveat

Kraken's spot OHLC API serves only the last 720 bars, so history older than ~30 days (at 1h) is backfilled from Kraken Futures charts (`PF_XBTUSD` / `PF_XRPUSD`). Futures prices track spot closely, but volume units differ from spot, so the volume filter is unreliable near the spot/futures seam.

### v2 candidates (not yet implemented)

1. **Geometry filter:** only take a trade when distance-to-target ≥ 1.5× distance-to-stop, and the target is at least ~1.2–1.5% away (≈4–5× round-trip cost).
2. **Confirmation candle:** enter only if the candle after the signal closes higher, filtering failed rejections at a small entry-price cost.
3. **Stronger trend filter:** require a rising 4h SMA50 (or an ADX threshold) for longs — no entries in flat/falling trend context.

*This system is a research and learning instrument. It places no orders, and nothing here is financial advice.*
