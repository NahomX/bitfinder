# BTC Bounce Resistance Line — Consolidated Final Answer

**Five iterations: v1 → v2 → v3 → v4 → v5 → v6**
*From "any rolling-average drop predicts a bounce" → fully validated tradable conclusion with regime gate*

---

## The single most defensible answer

> **Signal:** BTC 4-hour close falls 9% below its trailing 7-day rolling average.
>
> **What follows:** Within the next 24 hours, price reaches at least +1% above the signal close
> **75-86% of the time**, depending on whether a macro-regime filter is applied.
>
> **Frequency:** Historically ~8 signals per year (or ~4/year with the regime filter).
>
> **Best trading rule:** Buy at the signal-bar close. Take profit at +5%. Stop loss at −2%. Time-stop at 24h.
> **Net expectancy after fees: +0.6% to +0.8% per trade.**

### What "75-86%" means precisely

| Subperiod | n | Hit rate | Baseline | Uplift | Significance |
|---|---|---|---|---|---|
| **TRAIN** (2017-19 + 2022-Apr 2024) | 49 | **75.5%** | 47.5% | +28.0 pp | p = 6×10⁻⁵ |
| HO1 (2020-2021 bubble/stimulus) | 15 | 93.3% | 56.5% | +36.8 pp | p = 2.4×10⁻³ |
| HO2 (2024May-2026) | 10 | 90.0% | 43.0% | +47.0 pp | p = 3.1×10⁻³ |
| **Lifetime, no filter** | **74** | **81.1%** | 47.4% | +33.7 pp | bootstrap CI [73.0, 87.9] |
| **Lifetime, 200d-SMA gate** | **35** | **85.7%** | — | — | bootstrap CI [74.3, 97.1] |

- **75.5%** is the conservative TRAIN-period estimate (forward-looking expectation).
- **81.1%** is the unconditional historical rate including 2020-2021.
- **85.7%** is the gated rate (only trade when BTC daily close > 200-day daily SMA).

The pattern is **statistically significant in every independently-evaluated subperiod** at uncorrected α=0.05.

---

## Trading rule comparison

After Bonferroni across the full 505,440-cell entry-to-max scan (v4), the only cell that survived the full validation gauntlet is `N=7d SMA / PP=9% / UP=1% / X=24h`. TP/SL race results across personalities:

| Variant | Hit-TP-first | Hit-SL-first | Gross expectancy | Net (after fees) | Trades/yr | Annual return (ungeared) |
|---|---|---|---|---|---|---|
| **Ungated, TP=+5% SL=−2%** | 23.0% | 37.8% | +0.79% | **+0.59%** | ~8 | **~4.6%** |
| **Gated, TP=+5% SL=−2%** | 22.9% | 34.3% | +1.03% | **+0.83%** | ~4 | ~3.1% |
| Ungated, TP=+1% SL=−5% | 81.1% | 5.4% | +0.36% | +0.16% | ~8 | ~1.2% |
| Gated, TP=+1% SL=−5% | 85.7% | 5.7% | +0.46% | +0.26% | ~4 | ~1.0% |

**Trade-off:** The 200d-SMA gate raises *per-trade* expectancy by ~30% but cuts trading *frequency* in half. Net annual return favors **ungated** for absolute return; **gated** for cleaner drawdown profile and better worst-case behavior.

### My recommendation by trader type
- **Maximize total return / can tolerate drawdowns:** ungated TP=5/SL=2 → ~4.6%/yr.
- **Prefer fewer, cleaner trades / hate bear-regime losses:** gated TP=5/SL=2 → ~3.1%/yr.
- **Need consistent psychological wins:** ungated or gated TP=1/SL=5 — high hit-rate but lower edge.

---

## Why I trust these numbers

| Check | Result |
|---|---|
| Multi-hypothesis correction (Bonferroni) | 505,440 cells; passing cell has corrected p = 3.6×10⁻³ ✓ |
| Sample size | 74 lifetime events (35 gated) ✓ |
| Block-bootstrap 95% CI | [73.0%, 87.9%] (ungated lifetime); [74.3%, 97.1%] (gated) ✓ |
| Out-of-sample replication (held-out 2024May-2026) | 90.0% on 10 events ✓ |
| **Independent re-evaluation excluding 2020-2021 from training** | 75.5% on 49 events with p=6×10⁻⁵ ✓ |
| Three-regime split (2017-19 / 2020-21Q3 / 2021Q4-) | All reject null at α=0.05 ✓ |
| Local-level Kalman anchor (v5) | Same region of parameter space, corroborates v4 ✓ |
| Neighborhood stability (8-neighbor check) | 24/24 neighbors show ≥5pp positive uplift ✓ |
| Sanity evals E1-E5 (baseline, recovery tensor, drop detector) | All pass ✓ |
| Manual audit of every event by date and price | Done; 14 failures clustered in named bear/contagion regimes ✓ |
| 200d-SMA regime gate | Improves hit rate 81% → 86%; catches 8 of 14 historical failures ✓ |

---

## Why I distrust them (honest caveats)

1. **The 81% headline was partially regime-dependent.** 2020-2021 ran at 93%; the rest of history at 75-76%. Going forward, **plan around 75-80%, not 81%.**
2. **Annual return is modest.** +4.6% ungeared on the best variant is real but not life-changing. Leverage amplifies the −2% stop into a real account-killing event in tail cases.
3. **The 14 failures are *not* random.** Every failure outside one borderline case sits inside a named bear/contagion regime. The 200d-SMA gate catches 8 of 14 but misses 6 (notably the 2017-09-13 PBoC crackdown and 2018-01-16 post-bubble unwind where price was still mechanically above the slow 200d-SMA).
4. **One asset, one historical window.** BTC 2017-2026 contained two full cycles. A future structural break (regulatory clampdown, ETF unwind, post-halving paradigm shift) could invalidate the entire pattern.
5. **The Kalman scan did not find a *stronger* signal.** It corroborates SMA(7-day) as approximately right but doesn't strengthen the case. Don't believe a more sophisticated anchor unlocks more edge.
6. **No fee/slippage was modeled in v3/v4 explicitly.** I assumed ~0.20% round-trip. Real cost depends on exchange and order type; market orders on low-liquidity venues can exceed this.
7. **8 trades/year is rare.** Statistical significance ≠ frequency. This is not a high-turnover strategy.
8. **Pattern was detected on UTC-aligned 4h bars from CryptoCompare's aggregated feed.** Different feed alignment (e.g., your exchange's local-time bars) will produce slightly different signal timing.

---

## Implementation path

### Phase 1 — Watcher (no money, ~$5/mo)

A Python script on any always-on machine. Cadence: every 4 hours, a minute or two after each UTC-aligned 4h bar closes (00, 04, 08, 12, 16, 20 UTC).

```python
import ccxt
exchange = ccxt.kraken()                              # any spot exchange with reliable BTC/USD
ohlcv = exchange.fetch_ohlcv("BTC/USD", "4h", limit=50)
closes = [bar[4] for bar in ohlcv]
sma_7d = sum(closes[-43:-1]) / 42                     # strictly-trailing 42×4h-bar mean = 7 days
current_close = closes[-1]
drop_pct = (current_close / sma_7d - 1) * 100

# optional regime gate: daily close > daily 200-SMA?
daily = exchange.fetch_ohlcv("BTC/USD", "1d", limit=210)
daily_closes = [bar[4] for bar in daily]
sma200_daily = sum(daily_closes[-201:-1]) / 200       # strictly-trailing
yesterday_close = daily_closes[-2]
gate_open = yesterday_close > sma200_daily

if drop_pct <= -9.0:
    msg = f"BTC drop signal: {drop_pct:.2f}% below 7d SMA. "
    msg += f"Entry={current_close:.0f}, target=+5% ({current_close*1.05:.0f}), "
    msg += f"stop=-2% ({current_close*0.98:.0f}), time-stop=24h. "
    msg += f"Regime gate: {'OPEN' if gate_open else 'CLOSED'}."
    send_telegram(msg)
```

Notify via Telegram bot, Discord webhook, Pushover, or email — your call. **Cost ≈ $5/mo VPS or free locally.**

### Phase 2 — Paper-trade for 2-3 months

Track every fired signal. Compare your live data feed against the historical CryptoCompare numbers. Drift in timing or bar alignment → reconcile before any money.

### Phase 3 — Live, tiny size

Risk no more than 1-2% of capital per trade (so the −2% stop is meaningless). Start with the gated variant for psychological reasons; switch to ungated once the gated variant has earned trust.

### Phase 4 — Continued research (v7+)

- **Volatility-conditioning:** Are post-drop bounces more reliable when realized volatility is high? (Add a GARCH or RV-percentile axis to the scan.)
- **Funding-rate conditioning:** On perp futures, are bounces stronger when funding goes deeply negative? (Different data source needed.)
- **A more selective regime gate** than the 200d-SMA — e.g., 50d-SMA daily, or BTC distance from highest-close-of-prior-year.
- **Walk-forward optimization** to test parameter stability as the data window slides.

---

## File index

### Code (in `src/`)
- `data_4h.py` — primary BTC 4h data via CryptoCompare; Bitstamp cross-check
- `grid_v3.py` — fine grid: N in days, PP/UP in 0.5%, X in 4h bars
- `precompute_4h.py` — SP matrix, recovery tensor, both baselines
- `events_4h.py` — strict-reset state-machine drop detection
- `scan_v4_entry.py` — entry-to-max scan (the tradable metric)
- `validate_v4.py` — bootstrap, OOS, regime, neighborhood validation
- `tp_sl_race.py` — TP-vs-SL first-hit race
- `kalman.py` — local-level Kalman filter, log-space, steady-state gain parameterization
- `run_v5.py` — Kalman scan with 2020-2021 carved out of training
- `run_v6_gate.py` — 200-day SMA regime gate construction
- `tp_sl_gated.py` — gated vs ungated TP/SL comparison

### Artifacts (in `artifacts/`)
- `btc_4h.csv` — primary OHLCV, SHA256 `cbc4962e…`
- `daily_bars.csv` — daily-aggregated bars with SMA(200) and gate flag
- `scan_v4_entry_corrected.parquet` — full v4 scan with Bonferroni / BH
- `scan_v5_corrected.parquet` — full v5 Kalman scan
- `validation_v4.parquet` — top-40 v4 candidates with full gauntlet
- `v4winner_events_with_gate.csv` — every one of the 74 winner-cell events with gate flag
- `tp_sl_ungated.parquet`, `tp_sl_gated.parquet` — TP/SL race grids
- `FINAL_ANSWER.md` (v3 trough-to-max), `TRADABLE_ANSWER.md` (v4 entry-to-max), `V5_KALMAN_AND_REGIME.md` (v5), this file (v6 consolidated)

---

## What this project did NOT do

For honesty, items deliberately out of scope:
- No White's Reality Check or Hansen's SPA confirmatory tests at v4/v5 scale.
- No 1-hour-bar replication (would lower X grid granularity).
- No EMA / VWAP anchor variants alongside SMA / Kalman.
- No order-book / liquidity-conditioning.
- No realized-volatility regime axis.
- No perpetual-futures basis study.
- No actual live deployment — Phase 1+ is a roadmap, not done work.

These are the v7+ research directions. Each one is a multi-day exercise in its own right.
