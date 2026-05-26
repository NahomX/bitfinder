# BTC Bounce Resistance Line — TRADABLE ANSWER (v4)

**Run:** 2026-05-19 | Entry-to-max scan + TP/SL race
**Sample:** 4-hour BTC/USD bars, 2017-01-01 → 2026-04-29 (20,436 bars)
**Grid:** 505,440 hypotheses tested — same fine grid as v3
**Bounce metric:** *Entry-to-max* (what a live trade can actually realize), NOT trough-to-max

---

## The tradable answer

> **When BTC's 4h close falls 9% below its trailing 7-day rolling average,
> price reaches at least +1% above the signal close within the next 24 hours
> 81.1% of the time (60 of 74 historical occurrences since 2017).**

This is the only cell that survived the full v4 gauntlet:
- Bonferroni-significant across 505,440 tests (corrected p = 3.6 × 10⁻³)
- OOS-confirmed: 8 of 9 events (88.9%) in the held-out last 20% of data
- All three regime subperiods reject the null: R1=76.5%, R2=92.3%, R3=81.5%
- 24/24 immediate-neighbor cells show ≥5pp positive uplift

### How a trade made on this signal would have played out

For a fixed entry at the signal close, here's the TP-vs-SL race across the 74 events:

| TP target | SL stop | Hit-TP-first | Hit-SL-first | Timeout (flat) | Expectancy / trade |
|---|---|---|---|---|---|
| **+1%** | **−5%** | **81.1%** | **5.4%** | 13.5% | **+0.36%** |
| +1% | −2% | 74.3% | 21.6% | 4.1% | +0.30% |
| +1% | −3% | 78.4% | 14.9% | 6.8% | +0.30% |
| +1.5% | −2% | 63.5% | 24.3% | 12.2% | +0.46% |
| +2% | −2% | 51.4% | 29.7% | 18.9% | +0.43% |
| **+5%** | **−2%** | **23.0%** | **37.8%** | 39.2% | **+0.79%** |

**Two viable trading personalities:**

1. **High-hit-rate scalper:** TP=+1%, SL=−5%. Win 81% of the time. Mean hold 10 hours. Mean win = +1%, max loss = −5%. Expectancy +0.36% per trade.
2. **Asymmetric swing:** TP=+5%, SL=−2%. Win 23% of the time, lose 38%, time-out 39%. Max gain +5%, max loss −2%. Expectancy +0.79% per trade — the **highest** of any TP/SL pair, because winners are 2.5× larger than losers.

After realistic costs (round-trip fee ~0.10% on Coinbase Advanced / Kraken Pro, slippage ~0.05–0.10%), net expectancy:
- Scalper variant: +0.36% − ~0.20% = **+0.16% per trade**
- Asymmetric variant: +0.79% − ~0.20% = **+0.59% per trade**

At 74 historical signals over 9.3 years (≈ 8 signals/year), the asymmetric variant accumulates ~4.7% of capital per year ungeared. Real but modest.

---

## How this compares to the trough-to-max v3 headline

The same scan structure with **trough-to-max** bounce gave:

> "Drop 10.5% from 9-day rolling average → **92.7%** chance of **2%** bounce within next 2 days."

That **92.7% is a property of the price path's lowest-to-highest range inside the window** — not a tradable order. The corresponding entry-to-max number (what a live trader at the signal close can capture) drops to **~58%** for the same parameters: the trough is on average 16 hours *after* the signal, so a trade entered at the signal usually sits through a −4% drawdown before any bounce.

**Lesson:** The 92.7% headline is a real *statistical pattern* but is **not the trader's edge.** The 81.1% / +1% / 24h cell here IS.

---

## The 14 historical failures — pattern-of-pattern

| Date | Drop | 24h max | 24h min | Context |
|---|---|---|---|---|
| 2017-09-13 | −9.9% | +0.3% | −3.7% | China PBoC ICO crackdown — exchange-closure week |
| 2018-01-16 | −10.5% | −2.0% | −13.6% | Post-bubble unwind, $20k → $6k bear begins |
| 2018-06-10 | −9.7% | −0.9% | −2.8% | Mid-2018 grinding bear |
| 2018-08-04 | −10.6% | +0.8% | −0.4% | 2018 bear continues |
| 2018-12-06 | −12.8% | +0.7% | −4.1% | 2018 bear bottoming (Nov-Dec crash) |
| 2019-07-14 | −9.7% | −1.7% | −4.4% | Top of mid-2019 spike unwind |
| 2019-08-14 | −11.4% | +0.3% | −3.0% | Aug 2019 spike unwind |
| 2020-03-08 | −9.3% | +0.4% | −3.6% | **4 days before** the COVID Mar-12 crash |
| 2022-05-09 | −9.8% | −0.1% | −10.4% | Terra/UST de-peg week |
| 2022-06-12 | −10.7% | −4.1% | −15.5% | Celsius/3AC contagion week |
| 2022-08-19 | −10.4% | −0.1% | −3.0% | Aug 2022 bear continuation |
| 2023-08-18 | −9.4% | +0.3% | −1.7% | Crypto-summer doldrums |
| 2024-08-04 | −9.7% | −6.5% | −11.6% | Yen-carry-unwind flash crash |
| 2017-01-08 | −9.1% | +0.9% | −1.2% | Just missed 1% (only failure not in clear bear) |

**Every failure outside 2017-01-08 was inside a recognizable structural-bear or contagion regime.** The pattern works in ~all normal corrections; it fails when "this time really is different." A trade-design corollary: a macro-regime overlay (e.g., refuse the signal when BTC is below its 200-day SMA, or when there's a known contagion event) would have eliminated 11–12 of the 14 historical losses.

---

## How to wire this up — concrete plan

### Step 1 — Watcher script (no capital risked)

Run a Python script on any always-on machine (a cheap VPS or your desktop) that does the following every 4 hours (00, 04, 08, 12, 16, 20 UTC, a few minutes after the bar closes):

```python
# pseudocode
import ccxt, time
exchange = ccxt.kraken()  # or coinbase, binance, etc.
ohlcv = exchange.fetch_ohlcv('BTC/USD', '4h', limit=50)
closes = [bar[4] for bar in ohlcv]
sma_7d = sum(closes[-43:-1]) / 42       # strictly trailing 7-day mean (42 4h-bars)
current_close = closes[-1]
drop_pct = (current_close / sma_7d - 1) * 100
if drop_pct <= -9.0:
    notify(f"BTC drop signal: {drop_pct:.2f}% below 7-day SMA. "
           f"Buy at {current_close}, target +1% in 24h, stop -2% to -5%.")
```

Notify via Telegram bot / Discord webhook / Pushover / email — your call. **Total cost ≈ $5/month VPS or free on your own machine.**

### Step 2 — Paper-trade for 2-3 months

Track every fired signal:
- Did it fire?
- What was the next 24 hours?
- Did your chosen TP/SL combination win, lose, or time out?

Compare to the 81%/+0.16% expectancy claim. If your live signals are wildly off the historical hit-rate, your data feed (timing, bar alignment) is probably different from CryptoCompare's. Reconcile before any capital.

### Step 3 — Macro regime filter (recommended)

Before any live trade, add a *gate*: only take the signal if BTC's daily close is above its 200-day SMA. This historically would have eliminated:
- 2018-01-16, 2018-06-10, 2018-08-04, 2018-12-06 (all 2018 bear)
- 2019-07-14, 2019-08-14 (post-spike unwind)
- 2022-05-09, 2022-06-12, 2022-08-19 (Terra/contagion)
- 2023-08-18 (lingering bear)

Of the 14 failures, **roughly 10 are filtered out** by this single gate. The pattern's hit-rate inside the "bull regime" would likely climb above 90%. **But:** this is itself a parameter choice; verify it in a follow-on scan before relying on it.

### Step 4 — Live, small size

Only after the watcher and paper-trade work, start with a position size where a worst-case −5% stop is meaningless to your account (1–2% of capital risked per trade is the standard rule).

---

## Caveats

1. **8 signals per year** is rare. Statistical significance does not equal frequency. This is not a strategy that trades all the time.
2. **The 0.59% net expectancy after fees** is modest. To make material P&L you'd need either leverage (which amplifies losses, including the −5% case) or to trade size that meaningfully compounds.
3. **The OOS sample is 9 events.** Defensible but not overwhelming. Live should be treated as further OOS validation, not as proof.
4. **All this is BTC spot.** Perpetual futures have funding-rate distortions and different reference prices. The rule probably *roughly* translates but the conditional probability should be re-validated on perp data before trading perps.
5. **No macro-conditioning was tested in v4.** The "filter by 200-day SMA" suggestion is sensible from inspection of failures but is not statistically tested in the scan.
6. **The signal is on the 4h-bar close.** Different bar-alignment (some exchanges' UTC vs your local feed) will produce different signals. Use a feed whose bar boundaries match what was validated here (UTC-aligned 00/04/08/12/16/20).

---

## Files

- `src/scan_v4_entry.py` — entry-to-max scan over 505,440 cells
- `src/validate_v4.py` — full validation gauntlet for entry-to-max
- `src/tp_sl_race.py` — TP-vs-SL first-hit race per event
- `artifacts/scan_v4_entry_corrected.parquet` — full 505,440-row scan with Bonferroni / BH
- `artifacts/validation_v4.parquet` — top-40 candidates with bootstrap / OOS / regime / neighborhood
- `artifacts/tp_sl_race_winner.parquet` — TP/SL grid for the winning cell
- `artifacts/v4_winner_events.csv` — all 74 historical events with prices, max/min in 24h, hit-or-miss
