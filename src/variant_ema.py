"""Variant v7: EMA anchor instead of SMA.

Replaces the strictly-trailing N-day SMA anchor with a strictly-trailing
exponential moving average (EMA). Everything else matches the v4 entry-to-max
pipeline: armed/triggered strict-reset drop detection, entry-to-max bounce,
unconditional baseline, one-sided binomial test, Bonferroni correction.

EMA construction
----------------
- Built in PRICE space (standard EMA of 4h closes). A log-space variant was
  considered; price-space is chosen because the v4 SMA is a price-space mean,
  so this keeps the anchor definition directly comparable (only the weighting
  kernel changes, not the space).
- Recursive update:  ema[t] = alpha*close[t] + (1-alpha)*ema[t-1]
  with alpha = 2 / (span + 1)  (standard pandas/TA "span" convention).
- STRICTLY TRAILING: the anchor used at bar t is the EMA computed THROUGH
  bar t-1, i.e. anchor[t] = ema[t-1]. So anchor[t] never sees close[t].
- Seeding / warm-up: the EMA recursion is seeded with the simple mean of the
  first `span` closes, and the anchor is marked NaN (invalid) for the first
  `span` bars so the EMA is "warmed up" by at least one span worth of data
  before any event can fire. This mirrors the SMA needing N valid bars.

EMA span grid
-------------
Spans equivalent to N-day SMA windows of 1,2,3,5,7,10,14,21,30,60,90,120 days.
An EMA with span S has the same center of mass as an SMA of length S, so we
use span_in_bars = N_days * 6 (6 four-hour bars per day). This is a SUBSET of
the v3 N grid (the daily resolution 1..30 is coarsened to the listed values
plus the long-context anchors), giving 12 spans.

Grid: 12 spans x 39 PP x 40 UP x 9 X.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests

SRC = Path(__file__).resolve().parent
ART = SRC.parent / "artifacts"
OUT = ART / "v7_ema"
sys.path.insert(0, str(SRC))

from grid_v3 import PP_GRID, UP_GRID, X_GRID  # noqa: E402
from events_4h import detect_drop_events  # noqa: E402
from precompute_4h import build_baseline_cdf  # noqa: E402

BARS_PER_DAY = 6

# EMA span grid, in DAYS, then converted to 4h-bar count.
EMA_SPAN_DAYS = [1, 2, 3, 5, 7, 10, 14, 21, 30, 60, 90, 120]
EMA_SPAN_BARS = [d * BARS_PER_DAY for d in EMA_SPAN_DAYS]


def build_ema_anchor(close: np.ndarray, span_bars: int) -> np.ndarray:
    """Strictly-trailing EMA anchor for one span.

    Returns an array `anchor` of length T where anchor[t] is the EMA computed
    through bar t-1 (never includes close[t]). The first `span_bars` entries
    are NaN (warm-up); anchor is valid from bar `span_bars` onward.
    """
    T = len(close)
    anchor = np.full(T, np.nan, dtype=np.float64)
    if span_bars >= T:
        return anchor
    alpha = 2.0 / (span_bars + 1.0)
    # ema[t] = EMA computed THROUGH bar t (inclusive).
    ema = np.empty(T, dtype=np.float64)
    # Seed: simple mean of first `span_bars` closes -> assign as ema at bar span_bars-1.
    seed = float(close[:span_bars].mean())
    ema[:span_bars] = seed  # placeholder for warm-up region (not used as anchor)
    ema[span_bars - 1] = seed
    for t in range(span_bars, T):
        ema[t] = alpha * close[t] + (1.0 - alpha) * ema[t - 1]
    # Strictly trailing: anchor[t] = ema[t-1]. Valid only once warm-up complete.
    # ema[span_bars-1] is the seed (mean of first span bars) -> anchor[span_bars] valid.
    anchor[span_bars:] = ema[span_bars - 1:T - 1]
    return anchor


def build_anchor_matrix(close: np.ndarray, span_bars_list: list[int]) -> np.ndarray:
    T = len(close)
    out = np.full((len(span_bars_list), T), np.nan)
    for i, sb in enumerate(span_bars_list):
        out[i] = build_ema_anchor(close, sb)
    return out


def run_scan_entry(close, anchor, max_rec, span_grid, PP_grid, UP_grid, X_grid, baseline_unc):
    """Entry-to-max scan, mirrors src/scan_v4_entry.run_scan_entry but the
    anchor rows are indexed by EMA span instead of SMA N."""
    rows = []
    UP_arr = np.array(UP_grid) / 100.0
    t0 = time.time()
    for si, span in enumerate(span_grid):
        anchor_row = anchor[si]
        for PP in PP_grid:
            events = detect_drop_events(close, anchor_row, float(PP))
            if len(events) == 0:
                for xi, X in enumerate(X_grid):
                    for ui, UP in enumerate(UP_grid):
                        rows.append(dict(span_bars=int(span), PP=float(PP), UP=float(UP),
                                         X=int(X), n_events=0, n_success=0,
                                         p_conditional=float("nan"),
                                         p_baseline=float(baseline_unc[xi, ui]),
                                         p_value_raw=1.0,
                                         mean_bounce_entry_pct=float("nan"),
                                         median_bounce_entry_pct=float("nan")))
                continue
            ev_max_rec = max_rec[events, :]
            for xi, X in enumerate(X_grid):
                col = ev_max_rec[:, X - 1]
                valid = ~np.isnan(col)
                n = int(valid.sum())
                if n == 0:
                    for ui, UP in enumerate(UP_grid):
                        rows.append(dict(span_bars=int(span), PP=float(PP), UP=float(UP),
                                         X=int(X), n_events=0, n_success=0,
                                         p_conditional=float("nan"),
                                         p_baseline=float(baseline_unc[xi, ui]),
                                         p_value_raw=1.0,
                                         mean_bounce_entry_pct=float("nan"),
                                         median_bounce_entry_pct=float("nan")))
                    continue
                vals = col[valid] - 1.0
                succ_mat = vals[:, None] >= UP_arr[None, :]
                k_succ = succ_mat.sum(axis=0)
                p_cond = k_succ / n
                p_bases = baseline_unc[xi]
                p_vals = np.clip(1.0 - binom.cdf(k_succ - 1, n, p_bases), 0.0, 1.0)
                mean_b = float(vals.mean())
                median_b = float(np.median(vals))
                for ui, UP in enumerate(UP_grid):
                    rows.append(dict(
                        span_bars=int(span), PP=float(PP), UP=float(UP), X=int(X),
                        n_events=n, n_success=int(k_succ[ui]),
                        p_conditional=float(p_cond[ui]),
                        p_baseline=float(p_bases[ui]),
                        p_value_raw=float(p_vals[ui]),
                        mean_bounce_entry_pct=mean_b * 100,
                        median_bounce_entry_pct=median_b * 100))
        print(f"  scanned span {si+1}/{len(span_grid)} "
              f"(span={span} bars / {span//BARS_PER_DAY}d), elapsed {time.time()-t0:.1f}s")
    return pd.DataFrame(rows)


def apply_corrections(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    df = df.copy()
    pvals = df["p_value_raw"].fillna(1.0).to_numpy()
    n = len(pvals)
    bonf = np.minimum(pvals * n, 1.0)
    df["p_value_bonferroni"] = bonf
    df["reject_bonf_05"] = bonf <= alpha
    reject_bh, p_bh, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    df["p_value_bh"] = p_bh
    df["reject_bh_05"] = reject_bh
    return df


def main():
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    max_rec = d["max_rec"]
    T = len(close)
    grid_size = len(EMA_SPAN_BARS) * len(PP_GRID) * len(UP_GRID) * len(X_GRID)
    print(f"T={T} 4h bars")
    print(f"EMA spans (days): {EMA_SPAN_DAYS}")
    print(f"EMA spans (4h-bars): {EMA_SPAN_BARS}")
    print(f"Grid: {grid_size:,} cells "
          f"({len(EMA_SPAN_BARS)} spans x {len(PP_GRID)} PP x {len(UP_GRID)} UP x {len(X_GRID)} X)")
    print(f"Bonferroni per-test threshold @ alpha=0.05 = {0.05/grid_size:.3e}")

    print("building EMA anchor matrix (strictly trailing)...")
    anchor = build_anchor_matrix(close, EMA_SPAN_BARS)

    # Unconditional baseline is anchor-independent (depends only on close + max_rec).
    baseline_unc = build_baseline_cdf(close, list(X_GRID), list(UP_GRID), max_rec)

    print("running EMA-anchor entry-to-max scan...")
    t0 = time.time()
    df = run_scan_entry(close, anchor, max_rec, EMA_SPAN_BARS,
                        list(PP_GRID), list(UP_GRID), list(X_GRID), baseline_unc)
    print(f"scan done in {time.time()-t0:.1f}s, {len(df):,} rows")

    df["span_days"] = (df["span_bars"] / BARS_PER_DAY).round().astype(int)
    df["uplift"] = df["p_conditional"] - df["p_baseline"]
    df = apply_corrections(df, alpha=0.05)

    df.to_parquet(OUT / "scan_v7_ema.parquet")

    n_bonf = int(df["reject_bonf_05"].sum())
    n_bh = int(df["reject_bh_05"].sum())
    surv80 = df[df["reject_bonf_05"] & (df["n_events"] >= 30) & (df["p_conditional"] >= 0.80)]
    surv90 = df[df["reject_bonf_05"] & (df["n_events"] >= 30) & (df["p_conditional"] >= 0.90)]
    print(f"\nBonferroni reject: {n_bonf:,}")
    print(f"BH-FDR reject: {n_bh:,}")
    print(f"survivors (Bonf & n>=30 & p_cond>=0.80): {len(surv80):,}")
    print(f"survivors (Bonf & n>=30 & p_cond>=0.90): {len(surv90):,}")

    cols = ["span_days", "span_bars", "PP", "UP", "X", "n_events", "n_success",
            "p_conditional", "p_baseline", "uplift", "p_value_raw",
            "p_value_bonferroni", "mean_bounce_entry_pct"]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    # Survivors sorted by Bonferroni p-value.
    surv_sorted = surv80.sort_values("p_value_bonferroni")
    surv_sorted[cols].to_csv(OUT / "survivors_by_bonferroni.csv", index=False)
    print("\nTop 20 survivors by Bonferroni p-value (n>=30, p_cond>=0.80):")
    print(surv_sorted[cols].head(20).to_string(index=False))

    # Best by uplift.
    surv_by_uplift = surv80.sort_values("uplift", ascending=False)
    surv_by_uplift[cols].to_csv(OUT / "survivors_by_uplift.csv", index=False)
    print("\nTop 20 survivors by uplift:")
    print(surv_by_uplift[cols].head(20).to_string(index=False))

    # Direct comparison to the v4 SMA winner cell coordinates: PP=9, UP=1, X=24.
    print("\n--- EMA cells at v4-winner coordinates (PP=9.0, UP=1.0, X=24) ---")
    match = df[(df["PP"] == 9.0) & (df["UP"] == 1.0) & (df["X"] == 24)]
    print(match[cols].sort_values("span_days").to_string(index=False))
    match[cols].to_csv(OUT / "v4winner_coords_across_ema_spans.csv", index=False)

    # 7-day span specifically (closest analog to the v4 7-day SMA).
    print("\n--- Best 7-day-span EMA cells (Bonf survivors, top 10 by p) ---")
    s7 = surv_sorted[surv_sorted["span_days"] == 7]
    if len(s7):
        print(s7[cols].head(10).to_string(index=False))
    else:
        print("  (no Bonferroni survivors at span=7d with p_cond>=0.80)")

    # Full scan summary csv.
    df.to_csv(OUT / "scan_v7_ema_full.csv", index=False)
    print(f"\nartifacts written to {OUT}")

    return df, surv80


if __name__ == "__main__":
    main()
