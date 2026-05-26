# v7 — Five Variant Stress-Tests of the Bounce Hypothesis

Five independent agents each changed ONE dimension of the v4 entry-to-max
methodology and re-ran the scan. Question for each: does the variant
**strengthen, match, or weaken** the established v4 finding
(drop 9% from 7-day SMA → ~81% chance of +1% entry-to-max bounce in 24h)?

| # | Variant | Change | Verdict |
|---|---|---|---|
| 1 | EMA anchor | Exponential MA instead of SMA | **MATCH** |
| 2 | Volume-conditioned | Split events by drop-bar volume | **NO EFFECT** |
| 3 | Volatility-regime | Split events by trailing realized vol | **REGIME-DEPENDENT** |
| 4 | Intraday high/low | Wick-based drop trigger + high-based bounce | **WEAKENS** |
| 5 | Reset rule | window_expiry instead of strict return-to-SP | **WEAKENS** |

**Bottom line: none of the five strengthens the v4 finding.** The original methodology choices (SMA anchor, close-to-close definitions, strict reset) were sound. One nuance worth keeping: the edge is concentrated in high-volatility regimes.

---

## 1. EMA anchor — MATCH

EMA built in price space, `alpha = 2/(span+1)`, strictly trailing, spans equivalent to the N-day SMA grid. At the exact v4 coordinates (PP=9, UP=1, X=24h) no EMA span beats the SMA: the best (3-day-span EMA) gives 98% conditional but raw p=4.7×10⁻⁶ → Bonferroni p=0.76 (fails). EMA's headline survivors look strong only because they sit at a *different* region (deeper drops PP≈10.5-11, X=2d), not a better version of the v4 cell. The faster-reacting EMA detects more, earlier events but does not produce a cleaner edge.

## 2. Volume-conditioned — NO EFFECT (redundant)

High-volume "capitulation" hypothesis fails because **deep drops are intrinsically high-volume**: at PP=9%, the drop-bar volume/trailing-median ratio has a 10th percentile of 1.38 — virtually every deep drop is already a volume spike. The low-volume bucket at the v4 cell has only 3 events — untestable. Where a genuine low-vol sample exists (shallow 1-3.5% dips), high volume slightly *weakened* the bounce rate (−6.5pp) — the opposite of the hypothesis. Above/below-median volume is the wrong instrument; a within-drop volume gradient would be needed to isolate any capitulation effect.

## 3. Volatility-regime — REGIME-DEPENDENT (the one real nuance)

Trailing 30-day realized volatility, split high/low vs trailing median. **Across the full 505k-cell grid, Bonferroni-significant post-drop structure survives only in the high-volatility stratum (29 survivors, best p=1.9×10⁻⁷); the low-volatility stratum has zero survivors (best p=0.076).** Tercile split sharpens it: at the v4 cell, tercile-high reaches 95.8% (23/24) vs tercile-low 82.1% with no significance. Consistent with the mechanism — in high vol, drops overshoot and snap back; in calm markets a drop is more likely a genuine trend change. **Caveat:** after per-stratum Bonferroni no v4-region cell survives in either regime, and high-vol periods cluster in time (2018, 2020, 2022), so this may reflect a few episodes rather than a stable law.

## 4. Intraday high/low — WEAKENS

Drop trigger on the bar LOW (wick-inclusive), bounce measured to the subsequent HIGH. This detects more events (90 vs 74 at the v4 cell) and raises the raw conditional rate to 92%, **but the matched baseline rises more** (highs are mechanically easy to hit) — to 84%. Uplift collapses from +15pp (close-to-close) to +8pp, and Bonferroni significance is destroyed (p=1.0). Verdict holds under both entry-price conventions tested. The honest comparison — uplift over a matched baseline — shows close-to-close is the stronger definition.

## 5. Reset rule (window_expiry) — WEAKENS per-event quality

The looser reset re-arms X+1 bars after a drop event regardless of price recovery. It generates far more events (5.6M summed over X vs 96k strict) and far more Bonferroni "survivors" (140 vs 32 at n≥30/p≥0.80) — **but that is more statistical power from more events, not a stronger pattern.** The decisive diagnostic: the *extra* events the looser rule admits (those not in the strict set) bounce at only **37.2%** vs the strict events' **60.1%** (pooled, UP=1%) — a −22.9pp quality gap. The extra events are "echo" drops inside extended downtrends that don't reliably bounce. At the v4 cell, the looser rule added ~19 events but conditional probability *fell* from 89.2% to 87.1%. **The strict return-to-SP reset was the correct design choice.**

---

## What this means for the project

The v7 stress-test confirms the v4 methodology is robust to reasonable alternative choices:

- **Anchor:** SMA is as good as EMA. No change warranted.
- **Definitions:** close-to-close beats high/low on honest uplift. No change warranted.
- **Reset rule:** strict return-to-SP correctly filters low-quality echo events. No change warranted.
- **Conditioning:** volume adds nothing; volatility regime is the one axis with signal — the edge lives in high-vol periods.

The single actionable refinement from all of v7: **consider gating the strategy to high-volatility regimes** (in addition to, or instead of, the 200-day SMA regime gate from v6). Both v6 and v7-variant-3 point the same direction — the bounce edge is a high-volatility, post-overshoot phenomenon, and is weak-to-absent in calm or structurally-bearish markets.

## Files

Per variant: `src/variant_{ema,volume,volatility,highlow,resetrule}.py`,
detailed scans in `artifacts/v7_{ema,volume,volatility,highlow,resetrule}/`.
