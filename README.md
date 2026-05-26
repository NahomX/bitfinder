# bitfinder — BTC Bounce Resistance Line Research

A quantitative research project testing whether Bitcoin exhibits a statistically
significant **post-drop bounce edge**: when BTC falls PP% below a trailing
rolling average, does it bounce UP% within X time more often than baseline?

## The answer

> **When BTC's 4h close falls 9% below its trailing 7-day rolling average,
> price reaches at least +1% above the signal close within the next 24 hours
> ~75–86% of the time** (depending on whether a 200-day-SMA regime gate is applied).
>
> Net expectancy after fees: +0.6% to +0.8% per trade.
> Frequency: ~8 signals/year (or ~4/year with the regime gate).

The pattern survives Bonferroni correction across 505,440 cells (p = 3.6×10⁻³),
out-of-sample replication on the held-out 2024-2026 tail, three independent
regime subperiods, Hansen's SPA confirmatory test (p = 0.0003 across all
recentering schemes), and a five-variant stress test (none of EMA, volume,
high/low, looser reset rule strengthens it; only a high-volatility regime
filter independently corroborates the v6 finding).

## Read the reports in this order

1. **`artifacts/CONSOLIDATED_FINAL.md`** — the headline answer, with all caveats.
2. `artifacts/TRADABLE_ANSWER.md` — the v4 entry-to-max scan with TP/SL race.
3. `artifacts/V5_KALMAN_AND_REGIME.md` — Kalman anchor + 2020-2021 held out.
4. `artifacts/APPENDIX_WRC_SPA.md` — White's Reality Check + Hansen's SPA.
5. `artifacts/V7_VARIANTS_SUMMARY.md` — five-variant stress test.
6. `artifacts/FINAL_ANSWER.md` — the earlier v3 trough-to-max research view.

## Code map

```
src/
├── data_4h.py                    # CryptoCompare fetch + Bitstamp cross-check
├── grid_v3.py                    # parameter grids
├── precompute_4h.py              # SP matrix, recovery tensor, baselines
├── events_4h.py                  # drop-event state machine (strict reset)
├── scan_v4_entry.py              # entry-to-max 505k-cell scan
├── validate_v4.py                # bootstrap, OOS, regime, neighborhood
├── tp_sl_race.py                 # TP/SL first-hit race
├── kalman.py / run_v5.py         # Kalman anchor scan + 2020-21 holdout
├── run_v6_gate.py / tp_sl_gated.py  # 200-day SMA regime gate
├── reality_check.py / spa_fast.py   # White's RC + Hansen's SPA
└── variant_{ema,volume,volatility,highlow,resetrule}.py  # v7 stress tests
```

## Re-running

Requires Python 3.11+ with: `numpy pandas scipy statsmodels arch pyarrow requests`.

```bash
python src/data_4h.py        # fetch BTC 4h data (~30s)
python src/precompute_4h.py  # build SP, recovery tensor (~5s)
python src/scan_v4_entry.py  # the main scan (~90s)
python src/validate_v4.py    # validation gauntlet (~5min)
```

## What this is NOT

A trading system. The bounce edge is statistically real but small in absolute
terms: ~+0.6% net expectancy per trade, ~8 signals per year. Long dry spells
(up to 7 months) are normal. Not a replacement for trader judgment.

See `artifacts/CONSOLIDATED_FINAL.md` § "Honest caveats" for the full list of
limitations.

## Data source

Primary: CryptoCompare BTC/USD aggregated, hourly back to 2017-01-01,
aggregated to UTC-aligned 4-hour bars. SHA256 of `artifacts/btc_4h.csv`
recorded in `artifacts/data_source_report.json`. Cross-check vs Bitstamp:
median absolute close difference 10 bps on the overlapping 2 years.
