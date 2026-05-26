"""VARIANT v7: Volume-conditioned drop events.

Hypothesis: a drop on HIGH trading volume is a liquidation cascade / capitulation
(forced selling that overshoots and snaps back), whereas a drop on LOW volume is
just drift. So high-volume drops should bounce MORE reliably than low-volume drops.

Method
------
- Anchor / drop-event detection / entry-to-max bounce: identical to the v4 baseline
  (src/scan_v4_entry.py + src/events_4h.py). SP(t) = strictly-trailing N-day SMA of
  4h closes; drop event fires on the armed/triggered strict-reset state machine when
  close(t) <= SP(t)*(1-PP/100); bounce success = max(close) over next X bars
  >= entry*(1+UP/100).
- Volume classification: for each bar t compute a STRICTLY-TRAILING median volume
  over the previous VOL_WIN bars (default 180 = 30 days of 4h bars; window is
  bars [t-VOL_WIN, t-1], excludes t itself). A drop event at bar t is:
    "high-volume" if volume[t] >  trailing_median[t]
    "low-volume"  if volume[t] <= trailing_median[t]
  Events whose trailing-median is NaN (insufficient history) are dropped from ALL
  three subsets so the subsets partition the same event set.
- For each (N, PP, UP, X) cell the entry-to-max scan is run THREE ways:
    (a) all   = all volume-classifiable events
    (b) hi    = high-volume events only
    (c) lo    = low-volume events only
  For each subset: conditional probability, baseline (unconditional, identical for
  all three), sample size, one-sided binomial p-value vs baseline.
- Bonferroni: applied per-subset across the FULL (N,PP,UP,X) grid (GRID_SIZE tests),
  matching the v4 baseline convention. p_value_bonferroni = min(p_raw * GRID_SIZE, 1).

Outputs (artifacts/v7_volume/):
  scan_volume_all.parquet / scan_volume_hi.parquet / scan_volume_lo.parquet
  scan_volume_combined.parquet  -- wide table, one row per cell, all 3 subsets
  v4_region.csv                 -- the v4-region cells, side by side
  summary.txt                   -- human-readable verdict
"""
from __future__ import annotations
import sys, time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
ART = ROOT / "artifacts"
OUT = ART / "v7_volume"
sys.path.insert(0, str(SRC))

from events_4h import detect_drop_events            # noqa: E402
from precompute_4h import build_baseline_cdf         # noqa: E402
from grid_v3 import N_GRID, PP_GRID, UP_GRID, X_GRID, GRID_SIZE, N_BARS_TO_DAYS, x_label  # noqa: E402

VOL_WIN = 180  # strictly-trailing window for the volume median, in 4h bars (= 30 days)


def trailing_median_volume(volume: np.ndarray, win: int) -> np.ndarray:
    """Strictly-trailing rolling median: out[t] = median(volume[t-win : t]).
    out[t] is NaN for t < win. Bar t itself is excluded (no look-ahead)."""
    s = pd.Series(volume)
    # shift(1) so the window ends at t-1 (strictly trailing, excludes t)
    return s.shift(1).rolling(window=win, min_periods=win).median().to_numpy()


def run_subset_scan(close, sp, max_rec, events_by_cell, baseline_unc, label):
    """events_by_cell: dict (ni, PP) -> np.ndarray of event bar indices for this subset."""
    rows = []
    UP_arr = np.array(UP_grid_local := UP_GRID) / 100.0
    t0 = time.time()
    for ni, N in enumerate(N_GRID):
        for PP in PP_GRID:
            events = events_by_cell[(ni, float(PP))]
            for xi, X in enumerate(X_GRID):
                p_bases = baseline_unc[xi]
                if len(events) == 0:
                    for ui, UP in enumerate(UP_GRID):
                        rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0, p_conditional=np.nan,
                                         p_baseline=float(p_bases[ui]), p_value_raw=1.0,
                                         mean_bounce_entry_pct=np.nan,
                                         median_bounce_entry_pct=np.nan))
                    continue
                col = max_rec[events, X - 1]
                valid = ~np.isnan(col)
                n = int(valid.sum())
                if n == 0:
                    for ui, UP in enumerate(UP_GRID):
                        rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0, p_conditional=np.nan,
                                         p_baseline=float(p_bases[ui]), p_value_raw=1.0,
                                         mean_bounce_entry_pct=np.nan,
                                         median_bounce_entry_pct=np.nan))
                    continue
                vals = col[valid] - 1.0
                succ_mat = vals[:, None] >= UP_arr[None, :]
                k_succ = succ_mat.sum(axis=0)
                p_cond = k_succ / n
                p_vals = np.clip(1.0 - binom.cdf(k_succ - 1, n, p_bases), 0.0, 1.0)
                mean_b = float(vals.mean()) * 100
                median_b = float(np.median(vals)) * 100
                for ui, UP in enumerate(UP_GRID):
                    rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                     n_events=n, n_success=int(k_succ[ui]),
                                     p_conditional=float(p_cond[ui]),
                                     p_baseline=float(p_bases[ui]),
                                     p_value_raw=float(p_vals[ui]),
                                     mean_bounce_entry_pct=mean_b,
                                     median_bounce_entry_pct=median_b))
        if (ni + 1) % 12 == 0 or ni == len(N_GRID) - 1:
            print(f"  [{label}] scanned N_idx {ni+1}/{len(N_GRID)}, elapsed {time.time()-t0:.1f}s")
    df = pd.DataFrame(rows)
    bonf = np.minimum(df["p_value_raw"].fillna(1.0).to_numpy() * len(df), 1.0)
    df["p_value_bonferroni"] = bonf
    df["reject_bonf_05"] = bonf <= 0.05
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {OUT}")

    # --- load data ---
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    sp = d["sp"]
    max_rec = d["max_rec"]
    csv = pd.read_csv(ART / "btc_4h.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    assert np.allclose(csv["close"].to_numpy(), close, equal_nan=True), "CSV/npz close mismatch"
    volume = csv["volume"].to_numpy().astype(float)
    T = len(close)
    print(f"T = {T} 4h bars; grid = {GRID_SIZE:,} cells; Bonferroni per-test alpha = {0.05/GRID_SIZE:.3e}")

    # --- volume classification (strictly trailing) ---
    tmed = trailing_median_volume(volume, VOL_WIN)
    vol_ok = ~np.isnan(tmed)
    is_high = np.zeros(T, dtype=bool)
    is_high[vol_ok] = volume[vol_ok] > tmed[vol_ok]
    is_low = vol_ok & ~is_high
    print(f"Volume window = {VOL_WIN} bars ({VOL_WIN//6} days), strictly trailing.")
    print(f"Bars with valid trailing median: {vol_ok.sum()} / {T} "
          f"({vol_ok.sum()/T*100:.1f}%); first valid bar index = {int(np.argmax(vol_ok))}")
    print(f"Of classifiable bars: high-vol {is_high.sum()} ({is_high[vol_ok].mean()*100:.1f}%), "
          f"low-vol {is_low.sum()} ({is_low[vol_ok].mean()*100:.1f}%)")

    # --- baseline (unconditional, entry-to-max) -- identical for all 3 subsets ---
    baseline_unc = build_baseline_cdf(close, X_GRID, UP_GRID, max_rec)

    # --- detect events once per (N,PP); split into all/hi/lo ---
    events_all, events_hi, events_lo = {}, {}, {}
    n_total_ev = n_excluded = 0
    for ni, N in enumerate(N_GRID):
        sp_row = sp[ni]
        for PP in PP_GRID:
            ev = detect_drop_events(close, sp_row, float(PP))
            classif = ev[vol_ok[ev]] if len(ev) else ev          # drop unclassifiable
            n_total_ev += len(ev)
            n_excluded += len(ev) - len(classif)
            events_all[(ni, float(PP))] = classif
            events_hi[(ni, float(PP))] = classif[is_high[classif]] if len(classif) else classif
            events_lo[(ni, float(PP))] = classif[is_low[classif]] if len(classif) else classif
    print(f"Total raw events across grid: {n_total_ev}; excluded (no trailing median): "
          f"{n_excluded} ({n_excluded/max(n_total_ev,1)*100:.2f}%)")

    # --- scan three ways ---
    print("\nScanning ALL events...")
    df_all = run_subset_scan(close, sp, max_rec, events_all, baseline_unc, "all")
    print("Scanning HIGH-volume events...")
    df_hi = run_subset_scan(close, sp, max_rec, events_hi, baseline_unc, "hi")
    print("Scanning LOW-volume events...")
    df_lo = run_subset_scan(close, sp, max_rec, events_lo, baseline_unc, "lo")

    df_all.to_parquet(OUT / "scan_volume_all.parquet")
    df_hi.to_parquet(OUT / "scan_volume_hi.parquet")
    df_lo.to_parquet(OUT / "scan_volume_lo.parquet")

    # --- combined wide table ---
    keys = ["N", "PP", "UP", "X"]
    comb = df_all[keys + ["p_baseline"]].copy()
    for tag, df in (("all", df_all), ("hi", df_hi), ("lo", df_lo)):
        m = df[keys + ["n_events", "n_success", "p_conditional",
                       "p_value_raw", "p_value_bonferroni", "reject_bonf_05",
                       "mean_bounce_entry_pct"]].copy()
        m = m.rename(columns={c: f"{c}_{tag}" for c in m.columns if c not in keys})
        comb = comb.merge(m, on=keys, how="left")
    comb.to_parquet(OUT / "scan_volume_combined.parquet")

    # --- v4-region slice ---
    # v4 baseline: N~7d (=42 bars), PP~9%, UP~1%, X~24 bars (24h... note 24 bars = 4 days;
    # "+1% within 24h" => 24h = 6 bars). Report a small neighbourhood around both readings.
    n7 = 42  # 7 days
    region = comb[(comb["N"] == n7) &
                  (comb["PP"].between(8.0, 10.0)) &
                  (comb["UP"].between(0.5, 1.5)) &
                  (comb["X"].isin([6, 24]))].copy()
    region = region.sort_values(["PP", "UP", "X"])
    region.to_csv(OUT / "v4_region.csv", index=False)

    # --- summary ---
    def fmt_pct(x):
        return "  nan" if pd.isna(x) else f"{x*100:5.1f}%"

    lines = []
    lines.append("=" * 78)
    lines.append("VARIANT v7: VOLUME-CONDITIONED DROP EVENTS -- SUMMARY")
    lines.append("=" * 78)
    lines.append(f"Volume class: strictly-trailing {VOL_WIN}-bar ({VOL_WIN//6}d) median of 4h volume.")
    lines.append("  high-vol drop = signal-bar volume >  trailing median")
    lines.append("  low-vol  drop = signal-bar volume <= trailing median")
    lines.append(f"Grid = {GRID_SIZE:,} cells; Bonferroni per-subset across full grid.")
    lines.append(f"Excluded events (no trailing median): {n_excluded}/{n_total_ev}")
    lines.append("")
    lines.append("-- v4-REGION CELLS (N=7d=42 bars) --")
    lines.append(f"{'PP':>5} {'UP':>5} {'X':>6} | {'n_all':>6} {'p_all':>7} | "
                 f"{'n_hi':>6} {'p_hi':>7} | {'n_lo':>6} {'p_lo':>7} | {'base':>7}")
    for _, r in region.iterrows():
        lines.append(
            f"{r['PP']:5.1f} {r['UP']:5.1f} {x_label(int(r['X'])):>6} | "
            f"{int(r['n_events_all']):6d} {fmt_pct(r['p_conditional_all']):>7} | "
            f"{int(r['n_events_hi']):6d} {fmt_pct(r['p_conditional_hi']):>7} | "
            f"{int(r['n_events_lo']):6d} {fmt_pct(r['p_conditional_lo']):>7} | "
            f"{fmt_pct(r['p_baseline']):>7}")

    # exact v4 winner: PP=9, UP=1, X=24h(=6 bars) and X=4d(=24 bars)
    lines.append("")
    lines.append("-- EXACT v4 WINNER CELL (N=7d, PP=9.0, UP=1.0) --")
    for X in (6, 24):
        w = comb[(comb["N"] == n7) & (comb["PP"] == 9.0) &
                 (comb["UP"] == 1.0) & (comb["X"] == X)]
        if len(w):
            r = w.iloc[0]
            lines.append(f"X={x_label(X)}: "
                         f"all  n={int(r['n_events_all']):3d} p={fmt_pct(r['p_conditional_all'])} "
                         f"praw={r['p_value_raw_all']:.2e} pbonf={r['p_value_bonferroni_all']:.2e}")
            lines.append(f"        hi   n={int(r['n_events_hi']):3d} p={fmt_pct(r['p_conditional_hi'])} "
                         f"praw={r['p_value_raw_hi']:.2e} pbonf={r['p_value_bonferroni_hi']:.2e}")
            lines.append(f"        lo   n={int(r['n_events_lo']):3d} p={fmt_pct(r['p_conditional_lo'])} "
                         f"praw={r['p_value_raw_lo']:.2e} pbonf={r['p_value_bonferroni_lo']:.2e}")
            lines.append(f"        baseline p={fmt_pct(r['p_baseline'])}")

    # --- overall: where conditioning helps, restricted to adequate samples ---
    lines.append("")
    lines.append("-- OVERALL (sample-adequacy n>=30 within each subset) --")
    adq = comb[(comb["n_events_all"] >= 30) &
               (comb["n_events_hi"] >= 30) &
               (comb["n_events_lo"] >= 30) &
               comb["p_conditional_all"].notna() &
               comb["p_conditional_hi"].notna() &
               comb["p_conditional_lo"].notna()].copy()
    lines.append(f"Cells with n>=30 in ALL three subsets simultaneously: {len(adq):,} "
                 f"of {len(comb):,}")
    if len(adq):
        adq["hi_minus_all"] = adq["p_conditional_hi"] - adq["p_conditional_all"]
        adq["hi_minus_lo"] = adq["p_conditional_hi"] - adq["p_conditional_lo"]
        n_hi_better = int((adq["hi_minus_all"] > 0).sum())
        lines.append(f"  mean p_cond  all={adq['p_conditional_all'].mean()*100:.2f}%  "
                     f"hi={adq['p_conditional_hi'].mean()*100:.2f}%  "
                     f"lo={adq['p_conditional_lo'].mean()*100:.2f}%")
        lines.append(f"  mean(p_hi - p_all) = {adq['hi_minus_all'].mean()*100:+.2f} pp  "
                     f"median = {adq['hi_minus_all'].median()*100:+.2f} pp")
        lines.append(f"  mean(p_hi - p_lo)  = {adq['hi_minus_lo'].mean()*100:+.2f} pp  "
                     f"median = {adq['hi_minus_lo'].median()*100:+.2f} pp")
        lines.append(f"  cells where p_hi > p_all: {n_hi_better}/{len(adq)} "
                     f"({n_hi_better/len(adq)*100:.1f}%)")
        # paired sign test on hi vs lo
        from scipy.stats import wilcoxon
        diff = (adq["p_conditional_hi"] - adq["p_conditional_lo"]).to_numpy()
        nz = diff[diff != 0]
        if len(nz) > 10:
            stat, pw = wilcoxon(nz)
            lines.append(f"  Wilcoxon signed-rank (p_hi vs p_lo, paired by cell): "
                         f"p={pw:.3e}  (n_nonzero={len(nz)})")

    # Bonferroni survivor counts per subset (n>=30)
    lines.append("")
    lines.append("-- BONFERRONI SURVIVORS (reject_bonf & n>=30 & p_cond>=0.80) --")
    for tag in ("all", "hi", "lo"):
        s = comb[comb[f"reject_bonf_05_{tag}"] &
                 (comb[f"n_events_{tag}"] >= 30) &
                 (comb[f"p_conditional_{tag}"] >= 0.80)]
        lines.append(f"  {tag:>3}: {len(s):,} survivors")
    lines.append("=" * 78)

    summary = "\n".join(lines)
    print("\n" + summary)
    (OUT / "summary.txt").write_text(summary, encoding="utf-8")
    print(f"\nSaved: {sorted(p.name for p in OUT.iterdir())}")


if __name__ == "__main__":
    main()
