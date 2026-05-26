"""VARIANT v7: Volatility-regime conditioning of the post-drop bounce edge.

Hypothesis: post-drop mean-reversion may behave differently in high-vol vs
low-vol regimes. Test whether the entry-to-max bounce edge concentrates in
one regime.

Method
------
- Reuses the established v4 entry-to-max methodology exactly:
    * Anchor SP(t) = strictly-trailing N-day SMA of 4h closes (precomputed in sp).
    * Drop event: armed/triggered strict-reset state machine (events_4h).
    * Bounce success(t,X,UP) = max(close[t+1..t+X]) / close[t] - 1 >= UP/100
      (max_rec[t, X-1] - 1 >= UP/100).
    * Baseline = unconditional P(max forward return >= UP within X) over all bars.
    * One-sided binomial test of conditional rate vs baseline; Bonferroni.
- Volatility regime:
    * rv(t) = std of 4h log returns over a strictly-trailing 180-bar (30-day)
      window that EXCLUDES bar t (uses returns ending at bar t-1).
    * At each drop event bar t, classify regime by comparing rv(t) against a
      strictly-trailing rolling MEDIAN of rv over the prior 360 bars (60 days,
      excludes bar t). Above median -> HIGH vol; below -> LOW vol.
      The trailing-median reference is itself causal (no look-ahead).
    * Also a tercile split (low/mid/high) using strictly-trailing rolling
      33rd/67th percentiles over a 720-bar (120-day) prior window.
- Scan: for each (N,PP,UP,X) cell, compute conditional P separately for
  (a) ALL events, (b) HIGH-vol events, (c) LOW-vol events (median split),
  plus terciles. Sample size, one-sided binomial p, Bonferroni correction.
- Adequacy: n>=30 threshold respected when drawing verdicts.

All windows are strictly trailing. No look-ahead.
"""
from __future__ import annotations
import sys
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binom

SRC = Path(__file__).resolve().parent
ART = SRC.parent / "artifacts"
OUT = ART / "v7_volatility"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))

from events_4h import detect_drop_events  # noqa: E402
from precompute_4h import build_baseline_cdf  # noqa: E402
from correct_4h import apply_corrections  # noqa: E402
from grid_v3 import N_GRID, PP_GRID, UP_GRID, X_GRID, N_BARS_TO_DAYS, GRID_SIZE  # noqa: E402

RV_WIN = 180        # 30-day trailing realized-vol window
MED_WIN = 360       # 60-day trailing window for the median reference
TERCILE_WIN = 720   # 120-day trailing window for tercile cutoffs
N_MIN = 30          # adequacy threshold


def trailing_realized_vol(close: np.ndarray, win: int) -> np.ndarray:
    """rv[t] = std of log returns over the win bars ending at t-1 (strictly trailing).

    log return r[t] = ln(close[t]/close[t-1]). rv[t] uses r[t-win..t-1], i.e. it
    excludes the return INTO bar t and the bar-t close entirely.
    """
    T = len(close)
    logret = np.full(T, np.nan)
    logret[1:] = np.log(close[1:] / close[:-1])
    rv = np.full(T, np.nan)
    # rv[t] = std(logret[t-win : t])  -> indices t-win .. t-1
    for t in range(win + 1, T):
        seg = logret[t - win:t]
        if np.all(np.isfinite(seg)):
            rv[t] = seg.std(ddof=1)
    return rv


def trailing_rolling_median(x: np.ndarray, win: int) -> np.ndarray:
    """med[t] = median of x[t-win : t] (strictly trailing, excludes bar t)."""
    s = pd.Series(x)
    # shift(1) so the window ends at t-1, then rolling median of length win
    return s.shift(1).rolling(win, min_periods=win).median().to_numpy()


def trailing_rolling_quantile(x: np.ndarray, win: int, q: float) -> np.ndarray:
    s = pd.Series(x)
    return s.shift(1).rolling(win, min_periods=win).quantile(q).to_numpy()


def binom_p(k: np.ndarray, n: int, p0: np.ndarray) -> np.ndarray:
    """One-sided P(X >= k) under Binom(n, p0)."""
    pv = 1.0 - binom.cdf(k - 1, n, p0)
    return np.clip(pv, 0.0, 1.0)


def scan_subset(close, sp, max_rec, baseline_unc, event_mask_fn, label):
    """Run the entry-to-max scan; event_mask_fn(event_idx_array) -> boolean keep mask."""
    rows = []
    UP_arr = np.array(UP_GRID) / 100.0
    t0 = time.time()
    for ni, N in enumerate(N_GRID):
        sp_row = sp[ni]
        for PP in PP_GRID:
            events = detect_drop_events(close, sp_row, float(PP))
            if len(events):
                keep = event_mask_fn(events)
                events = events[keep]
            ev_max_rec = max_rec[events, :] if len(events) else np.empty((0, max_rec.shape[1]))
            for xi, X in enumerate(X_GRID):
                p_bases = baseline_unc[xi]
                if len(events) == 0:
                    for ui, UP in enumerate(UP_GRID):
                        rows.append(dict(regime=label, N=int(N), PP=float(PP),
                                         UP=float(UP), X=int(X), n_events=0,
                                         n_success=0, p_conditional=np.nan,
                                         p_baseline=float(p_bases[ui]),
                                         p_value_raw=1.0,
                                         mean_bounce_entry_pct=np.nan,
                                         median_bounce_entry_pct=np.nan))
                    continue
                col = ev_max_rec[:, X - 1]
                valid = ~np.isnan(col)
                n = int(valid.sum())
                if n == 0:
                    for ui, UP in enumerate(UP_GRID):
                        rows.append(dict(regime=label, N=int(N), PP=float(PP),
                                         UP=float(UP), X=int(X), n_events=0,
                                         n_success=0, p_conditional=np.nan,
                                         p_baseline=float(p_bases[ui]),
                                         p_value_raw=1.0,
                                         mean_bounce_entry_pct=np.nan,
                                         median_bounce_entry_pct=np.nan))
                    continue
                vals = col[valid] - 1.0
                succ = vals[:, None] >= UP_arr[None, :]
                k_succ = succ.sum(axis=0)
                p_cond = k_succ / n
                p_vals = binom_p(k_succ, n, p_bases)
                mean_b = float(vals.mean()) * 100
                median_b = float(np.median(vals)) * 100
                for ui, UP in enumerate(UP_GRID):
                    rows.append(dict(regime=label, N=int(N), PP=float(PP),
                                     UP=float(UP), X=int(X), n_events=n,
                                     n_success=int(k_succ[ui]),
                                     p_conditional=float(p_cond[ui]),
                                     p_baseline=float(p_bases[ui]),
                                     p_value_raw=float(p_vals[ui]),
                                     mean_bounce_entry_pct=mean_b,
                                     median_bounce_entry_pct=median_b))
        if (ni + 1) % 12 == 0 or ni == len(N_GRID) - 1:
            print(f"  [{label}] N_idx {ni+1}/{len(N_GRID)}  {time.time()-t0:.1f}s")
    return pd.DataFrame(rows)


def main():
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    sp = d["sp"]
    max_rec = d["max_rec"]
    ts = pd.to_datetime(d["timestamp"])
    T = len(close)
    print(f"T={T} 4h bars  {ts[0]} .. {ts[-1]}")

    # ---- volatility series + regime classification ----
    rv = trailing_realized_vol(close, RV_WIN)
    rv_med = trailing_rolling_median(rv, MED_WIN)
    rv_q33 = trailing_rolling_quantile(rv, TERCILE_WIN, 1.0 / 3.0)
    rv_q67 = trailing_rolling_quantile(rv, TERCILE_WIN, 2.0 / 3.0)

    finite_rv = np.isfinite(rv)
    print(f"rv finite: {finite_rv.sum()} bars; rv (annualized-ish, raw 4h std) "
          f"min={np.nanmin(rv):.5f} med={np.nanmedian(rv):.5f} max={np.nanmax(rv):.5f}")

    # regime codes per bar: median split
    high_bar = np.where(np.isfinite(rv) & np.isfinite(rv_med), rv > rv_med, False)
    low_bar = np.where(np.isfinite(rv) & np.isfinite(rv_med), rv <= rv_med, False)
    classified_med = np.isfinite(rv) & np.isfinite(rv_med)
    # tercile codes per bar
    tlow = np.where(np.isfinite(rv) & np.isfinite(rv_q33), rv <= rv_q33, False)
    thigh = np.where(np.isfinite(rv) & np.isfinite(rv_q67), rv > rv_q67, False)
    tmid = np.where(np.isfinite(rv) & np.isfinite(rv_q33) & np.isfinite(rv_q67),
                    (rv > rv_q33) & (rv <= rv_q67), False)
    classified_ter = np.isfinite(rv) & np.isfinite(rv_q33) & np.isfinite(rv_q67)

    # baseline (unconditional, entry-to-max) -- same as v4
    baseline_unc = build_baseline_cdf(close, X_GRID, UP_GRID, max_rec)

    # mask functions: keep events whose bar-t regime matches
    masks = {
        "all":      lambda ev: np.ones(len(ev), dtype=bool),
        "high_vol": lambda ev: high_bar[ev],
        "low_vol":  lambda ev: low_bar[ev],
        "ter_low":  lambda ev: tlow[ev],
        "ter_mid":  lambda ev: tmid[ev],
        "ter_high": lambda ev: thigh[ev],
    }

    print(f"\nGrid: {GRID_SIZE:,} cells per regime")
    parts = []
    for label, fn in masks.items():
        print(f"scanning regime '{label}' ...")
        parts.append(scan_subset(close, sp, max_rec, baseline_unc, fn, label))
    df = pd.concat(parts, ignore_index=True)

    # Bonferroni: correct WITHIN each regime stratum across its own grid
    # (each stratum is an independent family of tests of size GRID_SIZE).
    corrected = []
    for label, g in df.groupby("regime"):
        gc = apply_corrections(g.reset_index(drop=True), alpha=0.05)
        corrected.append(gc)
    df = pd.concat(corrected, ignore_index=True)

    df.to_parquet(OUT / "scan_v7_volatility.parquet")
    print(f"\nsaved full scan: {OUT/'scan_v7_volatility.parquet'}  ({len(df):,} rows)")

    # ---------- diagnostics & reporting ----------
    # event-level regime distribution at the v4 winner cell (N=42 bars=7d, PP=9)
    n7 = 7 * 6
    ev_v4 = detect_drop_events(close, sp[N_GRID.index(n7)], 9.0)
    rep = {
        "rv_window_bars": RV_WIN, "median_ref_window_bars": MED_WIN,
        "tercile_ref_window_bars": TERCILE_WIN,
        "v4_winner_cell": "N=7d PP=9% UP=1% X=24bars(4d)",
        "v4_winner_n_events_total": int(len(ev_v4)),
    }
    if len(ev_v4):
        c = classified_med[ev_v4]
        rep["v4_winner_events_classified"] = int(c.sum())
        rep["v4_winner_n_high"] = int(high_bar[ev_v4].sum())
        rep["v4_winner_n_low"] = int(low_bar[ev_v4].sum())

    # pull the v4-region cells from the scan
    def cell(regime, N_days, PP, UP, X):
        n_bars = N_days * 6
        m = ((df.regime == regime) & (df.N == n_bars) & (df.PP == PP) &
             (df.UP == UP) & (df.X == X))
        sub = df[m]
        if len(sub) != 1:
            return None
        r = sub.iloc[0]
        return dict(regime=regime, N_days=N_days, PP=PP, UP=UP, X=X,
                    n_events=int(r.n_events), n_success=int(r.n_success),
                    p_conditional=None if pd.isna(r.p_conditional) else round(float(r.p_conditional), 4),
                    p_baseline=round(float(r.p_baseline), 4),
                    p_raw=None if pd.isna(r.p_value_raw) else float(r.p_value_raw),
                    p_bonferroni=None if pd.isna(r.p_value_bonferroni) else float(r.p_value_bonferroni),
                    reject_bonf=bool(r.reject_bonf_05))

    v4_region = []
    for regime in ["all", "high_vol", "low_vol", "ter_low", "ter_mid", "ter_high"]:
        for (Nd, PP, UP, X) in [(7, 9.0, 1.0, 24), (7, 9.0, 1.0, 12),
                                (7, 8.0, 1.0, 24), (7, 9.0, 0.5, 24),
                                (6, 9.0, 1.0, 24), (8, 9.0, 1.0, 24)]:
            c = cell(regime, Nd, PP, UP, X)
            if c:
                v4_region.append(c)
    v4_region_df = pd.DataFrame(v4_region)
    v4_region_df.to_csv(OUT / "v4_region_by_regime.csv", index=False)

    # survivor summary per regime (Bonferroni & n>=30 & p_cond>=0.80)
    surv_summary = {}
    for label, g in df.groupby("regime"):
        s = g[g.reject_bonf_05 & (g.n_events >= N_MIN) & (g.p_conditional >= 0.80)]
        s90 = g[g.reject_bonf_05 & (g.n_events >= N_MIN) & (g.p_conditional >= 0.90)]
        surv_summary[label] = dict(
            n_survivors_p80=int(len(s)),
            n_survivors_p90=int(len(s90)),
            n_bonf_reject=int(g.reject_bonf_05.sum()),
            n_cells_adequate=int((g.n_events >= N_MIN).sum()),
            best_p_bonf=float(g.loc[g.n_events >= N_MIN, "p_value_bonferroni"].min())
            if (g.n_events >= N_MIN).any() else None,
        )

    # best adequate survivor cell per regime
    best_cells = {}
    for label, g in df.groupby("regime"):
        g2 = g[(g.n_events >= N_MIN)].copy()
        if len(g2):
            top = g2.sort_values("p_value_bonferroni").iloc[0]
            best_cells[label] = dict(
                N_days=int(N_BARS_TO_DAYS.get(int(top.N), int(top.N))),
                PP=float(top.PP), UP=float(top.UP), X=int(top.X),
                n_events=int(top.n_events), p_conditional=round(float(top.p_conditional), 4),
                p_baseline=round(float(top.p_baseline), 4),
                p_bonferroni=float(top.p_value_bonferroni))

    rep["v4_region_cells"] = v4_region
    rep["survivor_summary"] = surv_summary
    rep["best_adequate_cell_per_regime"] = best_cells

    with open(OUT / "summary.json", "w") as f:
        json.dump(rep, f, indent=2, default=str)

    # console report
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n=== v4 winner cell event-regime split (N=7d, PP=9%) ===")
    print(json.dumps({k: rep[k] for k in rep if k.startswith("v4_winner")}, indent=2))
    print("\n=== v4-region cells: conditional P by regime ===")
    show = v4_region_df[v4_region_df.UP == 1.0]
    print(show.to_string(index=False))
    print("\n=== survivor summary per regime (Bonf & n>=30) ===")
    print(json.dumps(surv_summary, indent=2))
    print("\n=== best adequate cell per regime ===")
    print(json.dumps(best_cells, indent=2, default=str))
    print(f"\nartifacts written to {OUT}")


if __name__ == "__main__":
    main()
