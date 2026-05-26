"""Entry-to-max scan (tradable bounce definition).

Per drop event at bar t with close[t] = entry:
  bounce_entry[t, k] = max(close[t+1 : t+k+2]) / close[t] - 1   (already in max_rec[t, k] - 1)
  success(t, X, UP) = bounce_entry[t, X-1] >= UP/100
Baseline: P(max_rec[s, X-1] - 1 >= UP/100) over all valid s (unconditional).
Significance: one-sided binomial vs unconditional baseline.

Note vs v3 (trough-to-max): v3 finds the lowest close within the window then measures
recovery FROM that low. v4 measures recovery from the entry close. v4 is strictly
weaker (entry >= trough), so P(v4 success) <= P(v3 success) for the same (N,PP,UP,X).
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binom

ART = Path(__file__).resolve().parent.parent / "artifacts"


def run_scan_entry(close: np.ndarray, sp: np.ndarray, max_rec: np.ndarray,
                    N_grid, PP_grid, UP_grid, X_grid, baseline_unc) -> pd.DataFrame:
    from events_4h import detect_drop_events
    rows = []
    UP_arr = np.array(UP_grid) / 100.0
    t0 = time.time()
    for ni, N in enumerate(N_grid):
        sp_row = sp[ni]
        for PP in PP_grid:
            events = detect_drop_events(close, sp_row, float(PP))
            if len(events) == 0:
                for xi, X in enumerate(X_grid):
                    for ui, UP in enumerate(UP_grid):
                        rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0,
                                         p_conditional=float("nan"),
                                         p_baseline=float(baseline_unc[xi, ui]),
                                         p_value_raw=1.0,
                                         mean_bounce_entry_pct=float("nan"),
                                         median_bounce_entry_pct=float("nan"),
                                         mean_drawdown_entry_pct=float("nan")))
                continue
            # entry-to-max for each event, each horizon: max_rec[e, X-1] - 1
            ev_max_rec = max_rec[events, :]  # (n_events, X_max)
            for xi, X in enumerate(X_grid):
                col = ev_max_rec[:, X - 1]
                valid = ~np.isnan(col)
                n = int(valid.sum())
                if n == 0:
                    for ui, UP in enumerate(UP_grid):
                        rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0, p_conditional=float("nan"),
                                         p_baseline=float(baseline_unc[xi, ui]),
                                         p_value_raw=1.0,
                                         mean_bounce_entry_pct=float("nan"),
                                         median_bounce_entry_pct=float("nan"),
                                         mean_drawdown_entry_pct=float("nan")))
                    continue
                vals = col[valid] - 1.0  # convert ratio to pct return
                succ_mat = vals[:, None] >= UP_arr[None, :]
                k_succ = succ_mat.sum(axis=0)
                p_cond = k_succ / n
                p_bases = baseline_unc[xi]
                p_vals = 1.0 - binom.cdf(k_succ - 1, n, p_bases)
                p_vals = np.clip(p_vals, 0.0, 1.0)
                mean_b = float(vals.mean())
                median_b = float(np.median(vals))
                for ui, UP in enumerate(UP_grid):
                    rows.append(dict(
                        N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                        n_events=n, n_success=int(k_succ[ui]),
                        p_conditional=float(p_cond[ui]),
                        p_baseline=float(p_bases[ui]),
                        p_value_raw=float(p_vals[ui]),
                        mean_bounce_entry_pct=mean_b * 100,
                        median_bounce_entry_pct=median_b * 100,
                    ))
        if (ni + 1) % 4 == 0 or ni == len(N_grid) - 1:
            print(f"  scanned N_idx {ni+1}/{len(N_grid)}, elapsed {time.time()-t0:.1f}s")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from grid_v3 import N_GRID, PP_GRID, UP_GRID, X_GRID, GRID_SIZE
    from precompute_4h import build_baseline_cdf, build_recovery_tensor
    from correct_4h import apply_corrections
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    sp = d["sp"]
    max_rec = d["max_rec"]
    # need unconditional baseline (entry-to-max)
    baseline_unc = build_baseline_cdf(close, X_GRID, UP_GRID, max_rec)
    print(f"Grid: {GRID_SIZE:,} cells (entry-to-max)")
    print(f"Bonferroni per-test threshold @ alpha=0.05 = {0.05/GRID_SIZE:.2e}")
    print("\nentry-to-max baseline P(max forward return >= UP within X):")
    print(pd.DataFrame(baseline_unc[:, ::4],
                       index=[f"X={x}" for x in X_GRID],
                       columns=[f"UP={u}%" for u in UP_GRID[::4]]).round(3))

    t0 = time.time()
    df = run_scan_entry(close, sp, max_rec, N_GRID, PP_GRID, UP_GRID, X_GRID, baseline_unc)
    print(f"\nscan done in {time.time()-t0:.1f}s, {len(df):,} rows")
    df.to_parquet(ART / "scan_v4_entry.parquet")
    print("applying corrections...")
    df = apply_corrections(df, alpha=0.05)
    df.to_parquet(ART / "scan_v4_entry_corrected.parquet")
    n_bonf = int(df["reject_bonf_05"].sum())
    n_bh = int(df["reject_bh_05"].sum())
    surv = df[df["reject_bonf_05"] & (df["n_events"] >= 30) & (df["p_conditional"] >= 0.80)]
    surv_p90 = df[df["reject_bonf_05"] & (df["n_events"] >= 30) & (df["p_conditional"] >= 0.90)]
    surv_p95 = df[df["reject_bonf_05"] & (df["n_events"] >= 30) & (df["p_conditional"] >= 0.95)]
    print(f"  Bonferroni reject: {n_bonf:,}")
    print(f"  BH-FDR reject: {n_bh:,}")
    print(f"  survivors (Bonf & n>=30 & p_cond>=0.80): {len(surv):,}")
    print(f"  survivors (Bonf & n>=30 & p_cond>=0.90): {len(surv_p90):,}")
    print(f"  survivors (Bonf & n>=30 & p_cond>=0.95): {len(surv_p95):,}")
