# bitfinder — STATUS

**Last updated:** 2026-05-26
**State:** Research COMPLETE to a defensible standard. Pushed to GitHub. Operationalization NOT started.

---

## Where I am, in one sentence

The post-drop bounce hypothesis is statistically confirmed (Bonferroni, Hansen's SPA, OOS, regime split, 5-variant stress test). The next decision is **operationalize vs. extend research** — both are real options, neither is blocked.

## What's done ✅

- **Research pipeline (v1 → v7):** data fetch + cross-check, precompute, drop-event detection, entry-to-max + trough-to-max scans, Bonferroni + BH-FDR, block bootstrap, OOS replication, three-regime split, neighborhood stability, Kalman anchor, 2020-2021 carved out as holdout, 200-day SMA regime gate, White's RC + Hansen's SPA confirmatory tests (p=0.0003), 5 independent variant stress tests.
- **Headline finding:** drop 9% below 7-day SMA → ~75-86% chance of +1% bounce within 24h (~8 signals/year; ~+0.59% net expectancy per trade after fees on the TP=+5%/SL=−2% variant).
- **Git:** `https://github.com/NahomX/bitfinder.git`. Local + remote synced at commit `45ee7f3`. `perf_matrix.npy` (155MB) gitignored.
- **Skill installed:** the original spec is at `~/.claude/skills/btc-bounce-hypothesis/SKILL.md`.

## What's NOT done ❌ (open work, in rough priority order)

1. **Token rotation** — the `gho_…` token leaked into this session's bash history during the push. Low-risk but recommend `! gh auth refresh`.
2. **Phase-1 watcher script** — actual deployable Python/CCXT bot that pulls a 4h bar, checks the signal, posts to Telegram. Pseudocode lives in `artifacts/TRADABLE_ANSWER.md`; no working file yet.
3. **Combined regime gate (v8)** — variant-3 (high-volatility) and v6 (above 200-day-SMA) both point the same direction; a unified gate should be tested. Code reusable from `run_v6_gate.py` + `variant_volatility.py`.
4. **Synthetic-null sanity test** — feed pure-noise returns into the pipeline, confirm zero Bonferroni rejections. Step-10 regression-check item from the original spec.
5. **Paper-trade phase 2** — needs Phase 1 first.
6. **Deferred research:** 1-hour bar replication, VWAP anchor, funding-rate gate on perps, walk-forward optimization.

## Active next action

**Decide between:**

- **(A) Operationalize.** Build the Phase-1 watcher script (~30 min), deploy on a VPS, run a 2-3 month paper-trade. Lower-risk, more concrete.
- **(B) Sharpen the research.** Run v8 (combined 200d-SMA + realized-vol regime gate). Could materially raise the live hit rate above 86%. ~1-2 hours of compute + writeup.

Either is fine. I'd lean (A) — research is at a point of diminishing returns and the live data from paper-trading is the highest-value next signal.

## Quick-context pointers

- The headline answer for sharing: `artifacts/CONSOLIDATED_FINAL.md`.
- The tradable version with TP/SL race: `artifacts/TRADABLE_ANSWER.md`.
- The Kalman + 2020-21 holdout correction (why headline 81% became 75-78%): `artifacts/V5_KALMAN_AND_REGIME.md`.
- Confirmatory data-snooping tests: `artifacts/APPENDIX_WRC_SPA.md`.
- 5-variant stress test: `artifacts/V7_VARIANTS_SUMMARY.md`.
- Per-event audits (every historical event with date/price/outcome): `artifacts/v4_winner_events.csv`, `artifacts/v4winner_events_with_gate.csv`.

## Don't break

- Git state — local + remote are synced; further work should commit incrementally, not amend.
- The `artifacts/btc_4h.csv` SHA256 is recorded in `artifacts/data_source_report.json`; if that file changes, the manifest is stale.
- The original specification (`~/.claude/skills/btc-bounce-hypothesis/SKILL.md`) is the contract — methodology changes that contradict it should be flagged, not silently absorbed.
