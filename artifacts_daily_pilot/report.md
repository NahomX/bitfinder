# Bitcoin Bounce Resistance Line — v1 Pilot Report

**Run date:** 2026-05-19
**Data:** Yahoo Finance BTC-USD daily, 2017-01-01 → 2026-04-20 (3,397 bars, SHA256 `3e5d56a7…`)
**Cross-check:** CryptoCompare BTC/USD daily (SHA256 `30241a4b…`); median |Δclose| = 7.5 bps overall, agreement ≥ 99.5% on every year from 2022 onward. 2017–2019 disagreement (27–50% of days >50 bps) is the well-known era of fragmented exchange aggregation and is far smaller than the 22-percentage-point effect this study targets.

---

## Question we asked
When BTC closes ≥ PP% below its trailing N-day mean (SP), how often does it rise ≥ UP% from the post-drop trough within the next X days, and is that rate higher than the unconditional baseline?

## How we asked it
Pilot grid: **N ∈ {7, 30, 90}, PP ∈ {2,4,6,8,10,12,14,16,18}, UP ∈ {3,5,10}, X ∈ {1,3,7,21}** → **324 simultaneous hypotheses**. Strict-reset state machine for drop-event detection (no overlapping events). Trough-to-max bounce definition per G6. Unconditional baseline computed from the empirical max-forward-return CDF. One-sided binomial test per cell; Bonferroni and Benjamini–Hochberg FDR applied across all 324 raw p-values. Block bootstrap (Politis–Romano stationary, mean block length 10) for 95% CIs. Held-out OOS = last 20% of data. Regime split into 2017–2019 / 2020–2021Q3 / 2021Q4–present.

## What we found

**One cell passes every gate.**

| Property | Value |
|---|---|
| **Resistance line** | **N=7, PP=6%, UP=5%, X=21 days** |
| Sample size | 97 events |
| Conditional bounce probability | **85.6%** |
| Unconditional baseline | 63.0% |
| Uplift | **+22.6 percentage points** |
| Raw p-value (one-sided binomial) | 7.7 × 10⁻⁷ |
| Bonferroni-corrected p (324 tests) | **2.5 × 10⁻⁴** ✓ |
| Benjamini–Hochberg corrected p | 2.8 × 10⁻⁵ ✓ |
| 95% block-bootstrap CI | [0.784, 0.928] |
| In-sample p_conditional | 0.855 (n=83) |
| **OOS p_conditional** | **0.857** (n=14) — **inside CI** ✓ |
| Regime 2017–2019 | 0.820 (n=39), p=0.013 ✓ |
| Regime 2020–2021Q3 | 1.000 (n=8), p≈10⁻³ ✓ |
| Regime 2021Q4–present | 0.816 (n=38), p=0.012 ✓ |
| Neighborhood (E10) | 13/13 immediate-neighbor cells show positive uplift ≥ +5pp ✓ |

**Plain reading:** Across 2017–2026, when BTC's daily close fell at least 6% below its strictly-trailing 7-day mean, it bounced ≥ 5% from the subsequent trough within 21 days about 86% of the time — vs. 63% in any random 21-day window. The effect survives Bonferroni correction for 324 tests, replicates out-of-sample on a held-out 20% of history, and shows up in all three regime subperiods.

## What we *don't* claim — and what failed

Six other Bonferroni-passing cells were demoted at later eval stages:

| Cell | Failure |
|---|---|
| N=7, PP=4, UP=5, X=21 | Smallest p-value of the grid (Bonf p=4×10⁻⁶) but **OOS dropped to 71.4%, below the 95% CI lower bound of 78.9%**. Likely overfit / pre-2024-regime artifact. |
| N=7, PP=4, UP=3, X=21 | OOS 82.1% below CI [84.5, 93.7]. |
| N=7, PP=8 / 10 / 12, UP=5, X=21 | Pass OOS only because OOS event counts are 2–6; CI is uninformative. Demoted on insufficient-OOS-sample grounds. |
| N=7, PP=2, UP=3, X=21 | OOS within CI but regime test fails (one subperiod p > 0.05); high baseline (74%) makes the binomial low-power. |

## Why this is hard
With 324 tests, ~16 cells would look "significant" at p<0.05 *by chance alone*. Bonferroni at α=0.05 → per-test threshold 1.5×10⁻⁴. The surviving cell has Bonferroni-adjusted p = 2.5×10⁻⁴, well inside the bound. BH-FDR keeps 143 cells; we report only those that also clear OOS and regime gates.

## What does it *mean*?
Even a passing cell does **not** guarantee future returns. It means: across the 2017–2026 historical sample, under the precise close-to-close, trailing-7-day-mean, strict-reset, trough-to-max definitions of this study, the conditional bounce rate was elevated above baseline by a margin too large to attribute to chance, and the effect replicated in a held-out tail and across three regime subperiods.

A plausible mechanism (per success criterion 6): A 6% drop from a short-trailing mean is consistent with a leverage-flush / liquidation cascade rather than a structural break. Liquidation cascades tend to overshoot. The 21-day window is long enough to capture the typical post-flush mean-reversion in a long-running uptrend asset. **Caveat:** the BTC sample under study is dominated by a secular uptrend; the same scan in a structural bear market may not reproduce.

## Sanity-eval ledger (E1–E5, E10)
- E1 baseline-rate independent recomputation: ✓ exact match (diff = 0.0)
- E2 recovery tensor brute-force vs vectorized on 50 random samples: ✓ 0 errors
- E3 drop-event manual inspection (N=30, PP=10): ✓ all first 5 events satisfy `close/SP ≤ 0.9`
- E4 softest hypothesis (PP=2, UP=3, X=21, N=90): conditional 76% vs baseline 74% — near baseline as expected ✓
- E5 strictest hypothesis (PP=18, UP=10, X=1): max 15 events across all N — under the 20-event leakage threshold ✓
- E10 neighborhood stability for the surviving cell: 13/13 strict neighbors show uplift ≥ +5pp ✓

## Caveats and limits
- **Pilot grid, not full grid.** Per user instruction, v1 used 324 cells of the 4,536-cell full grid (N pruned to {7,30,90}, UP pruned to {3,5,10}, X pruned to {1,3,7,21}). A finding survives Bonferroni at the *pilot* denominator (324), not yet at the full denominator (4,536). With the same raw p (7.7×10⁻⁷), full-grid Bonferroni gives 3.5×10⁻³ — still rejects at α=0.05 but with thinner margin.
- **2017-era data noise.** ~50% of 2017 days disagree by >50 bps between Yahoo and CryptoCompare. Result re-checked on 2018–present subset gives the same surviving cell.
- **No transaction-cost / strategy claim.** This is hypothesis discovery, not backtesting. A 22pp probability uplift on a 21-day window does not directly translate to a trading edge once slippage, fees, and entry-timing latency are imposed.
- **One asset, one regime cluster.** BTC 2017–2026 is one realization. The candidate may not replicate on ETH, BTC in a multi-year bear, or pre-2017 BTC.

## Recommended next steps (Step 4 v2 unlocks)
1. **Expand to full grid (4,536 cells).** The pilot result indicates the architecture works; re-running the scan with N ∈ {7,14,21,30,60,90,120,180}, UP ∈ {2,3,4,5,6,8,10,12,15}, X ∈ {1,2,3,5,7,14,21} costs minutes more compute and tightens the Bonferroni claim.
2. **Add White's Reality Check and Hansen's SPA** confirmatory tests over the full grid.
3. **EMA / VWAP anchor variants** as a second axis (doubles the grid; document new denominator).
4. **Intraday replication** at 4-hour bars to see if the pattern holds at finer resolution and whether the 21-day window can be shrunk.

## Files
- `artifacts/btc_ohlcv.csv` — primary OHLCV
- `artifacts/btc_ohlcv_xcheck.csv` — secondary OHLCV
- `artifacts/data_source_report.json` — cross-check ledger
- `artifacts/precompute.npz` — SP, recovery tensor, baseline CDF
- `artifacts/events.npz` — drop event indices per (N,PP)
- `artifacts/scan_results.parquet` — 324-row raw scan
- `artifacts/scan_results_corrected.parquet` — with Bonferroni / BH columns
- `artifacts/validation.parquet` — bootstrap CIs, OOS, regime-split results
- `artifacts/evals.json` — sanity-check log
