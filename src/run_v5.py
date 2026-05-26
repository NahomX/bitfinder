"""v5: Kalman anchor + 2020-2021 excluded from training.

Pipeline:
1. Compute Kalman filter SP[K, t] for each K in K_GRID.
2. Detect drop events per (K, PP) with strict-reset state machine.
3. Slice events by date into TRAIN / HO1 (2020-2021) / HO2 (2024Q2-).
4. For each (K, PP, UP, X), compute conditional success rate on TRAIN events.
   Significance via one-sided binomial vs entry-to-max unconditional baseline
   computed on TRAIN period only.
5. Apply Bonferroni / BH corrections.
6. Validate top cells on HO1 and HO2 independently.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binom

ART = Path(__file__).resolve().parent.parent / "artifacts"


# Kalman gain grid
K_GRID = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]

# Same drop/bounce/window grid as v4
import numpy as _np
PP_GRID = list(_np.arange(1.0, 20.5, 0.5).round(2))   # 39
UP_GRID = list(_np.arange(0.5, 20.5, 0.5).round(2))   # 40
X_GRID = [1, 2, 3, 6, 12, 24, 48, 96, 168]            # 9

GRID_SIZE = len(K_GRID) * len(PP_GRID) * len(UP_GRID) * len(X_GRID)


def detect_drop_events_kalman(close: np.ndarray, sp_row: np.ndarray, PP: float) -> np.ndarray:
    """Same strict-reset state machine but SP comes from Kalman, not SMA."""
    T = len(close)
    thresh_mult = 1.0 - PP / 100.0
    events = []
    armed = True
    first_valid = int(np.argmax(~np.isnan(sp_row)))
    for t in range(first_valid + 1, T):
        sp_t = sp_row[t]
        if np.isnan(sp_t):
            continue
        if armed:
            if close[t] <= sp_t * thresh_mult:
                events.append(t)
                armed = False
        else:
            if close[t] >= sp_t:
                armed = True
    return np.array(events, dtype=np.int64)


def baseline_entry_to_max_on_indices(close: np.ndarray, valid_t_mask: np.ndarray,
                                       X: int, UP: float, max_rec: np.ndarray) -> float:
    """P(max forward return >= UP within X bars) restricted to bars where valid_t_mask is True.
    Uses precomputed max_rec[t, X-1]."""
    col = max_rec[:, X - 1]
    # need valid_t_mask AND (col not nan)
    msk = valid_t_mask & ~np.isnan(col)
    if not msk.any():
        return float("nan")
    vals = col[msk] - 1.0
    return float((vals >= UP / 100.0).mean())


def main():
    print(f"K grid (steady-state gain): {K_GRID}")
    from kalman import half_life
    print(f"Half-lives (4h-bars): {[round(half_life(k),1) for k in K_GRID]}")
    print(f"Half-lives (days):    {[round(half_life(k)*4/24,2) for k in K_GRID]}")
    print(f"Grid size: {GRID_SIZE:,} cells. Bonferroni threshold = {0.05/GRID_SIZE:.2e}")

    # Load data and precomputed recovery tensor (from v3 - same close series)
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    ts = pd.to_datetime(d["timestamp"])
    max_rec = d["max_rec"]
    T = len(close)
    print(f"T = {T} bars; span {ts[0]} .. {ts[-1]}")

    # Define period masks
    ts_arr = pd.DatetimeIndex(ts)
    train_mask = (
        ((ts_arr >= pd.Timestamp("2017-01-01")) & (ts_arr < pd.Timestamp("2020-01-01"))) |
        ((ts_arr >= pd.Timestamp("2022-01-01")) & (ts_arr < pd.Timestamp("2024-05-01")))
    )
    train_mask = np.asarray(train_mask)
    ho1_mask = np.asarray((ts_arr >= pd.Timestamp("2020-01-01")) & (ts_arr < pd.Timestamp("2022-01-01")))
    ho2_mask = np.asarray(ts_arr >= pd.Timestamp("2024-05-01"))
    print(f"TRAIN bars: {train_mask.sum()} ({100*train_mask.mean():.1f}%)")
    print(f"HO1 (2020-2021) bars: {ho1_mask.sum()} ({100*ho1_mask.mean():.1f}%)")
    print(f"HO2 (2024Q2-) bars: {ho2_mask.sum()} ({100*ho2_mask.mean():.1f}%)")
    print(f"sum check: {train_mask.sum()+ho1_mask.sum()+ho2_mask.sum()} == {T}?",
          train_mask.sum()+ho1_mask.sum()+ho2_mask.sum() == T)

    print("\n[1/5] Building Kalman filter anchors...")
    from kalman import kalman_loglevel
    t0 = time.time()
    sp = kalman_loglevel(close, K_GRID)
    print(f"    SP shape {sp.shape}, elapsed {time.time()-t0:.1f}s")

    # Save Kalman filter outputs for later
    np.savez_compressed(
        ART / "kalman_sp.npz",
        sp=sp, close=close, timestamp=d["timestamp"],
        K_grid=np.array(K_GRID),
    )

    # Precompute baseline (entry-to-max) restricted to TRAIN bars
    print("[2/5] Building training-period entry-to-max baseline...")
    UP_arr = np.array(UP_GRID) / 100.0
    baseline_train = np.zeros((len(X_GRID), len(UP_GRID)))
    for xi, X in enumerate(X_GRID):
        col = max_rec[:T - X, X - 1]
        # which TRAIN bars t have valid X-forward window AND t in train
        mask = train_mask[:T - X] & ~np.isnan(col)
        if not mask.any():
            continue
        vals = col[mask] - 1.0
        for ui, UP in enumerate(UP_GRID):
            baseline_train[xi, ui] = float((vals >= UP_arr[ui]).mean())
    print(f"    baseline_train shape {baseline_train.shape}")

    print("[3/5] Running scan (training events only)...")
    t0 = time.time()
    rows = []
    for ki, K in enumerate(K_GRID):
        sp_row = sp[ki]
        for PP in PP_GRID:
            events_all = detect_drop_events_kalman(close, sp_row, float(PP))
            # restrict to TRAINING events
            events = events_all[train_mask[events_all]]
            if len(events) == 0:
                for xi, X in enumerate(X_GRID):
                    for ui, UP in enumerate(UP_GRID):
                        rows.append(dict(K=K, PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0,
                                         p_conditional=float("nan"),
                                         p_baseline=float(baseline_train[xi, ui]),
                                         p_value_raw=1.0))
                continue
            ev_max_rec = max_rec[events, :]  # (n_train_events, X_max)
            for xi, X in enumerate(X_GRID):
                col = ev_max_rec[:, X - 1]
                valid = ~np.isnan(col)
                n = int(valid.sum())
                if n == 0:
                    for ui, UP in enumerate(UP_GRID):
                        rows.append(dict(K=K, PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0, p_conditional=float("nan"),
                                         p_baseline=float(baseline_train[xi, ui]),
                                         p_value_raw=1.0))
                    continue
                vals = col[valid] - 1.0
                succ = vals[:, None] >= UP_arr[None, :]
                k_succ = succ.sum(axis=0)
                p_cond = k_succ / n
                p_bases = baseline_train[xi]
                p_vals = 1.0 - binom.cdf(k_succ - 1, n, p_bases)
                p_vals = np.clip(p_vals, 0.0, 1.0)
                for ui, UP in enumerate(UP_GRID):
                    rows.append(dict(K=K, PP=float(PP), UP=float(UP), X=int(X),
                                     n_events=n, n_success=int(k_succ[ui]),
                                     p_conditional=float(p_cond[ui]),
                                     p_baseline=float(p_bases[ui]),
                                     p_value_raw=float(p_vals[ui])))
        print(f"    scanned K={K} ({ki+1}/{len(K_GRID)}), elapsed {time.time()-t0:.1f}s")
    df = pd.DataFrame(rows)
    df.to_parquet(ART / "scan_v5.parquet")

    print("[4/5] Applying Bonferroni + BH corrections...")
    from statsmodels.stats.multitest import multipletests
    pvals = df["p_value_raw"].fillna(1.0).to_numpy()
    n = len(pvals)
    df["p_value_bonferroni"] = np.minimum(pvals * n, 1.0)
    df["reject_bonf_05"] = df["p_value_bonferroni"] <= 0.05
    _, p_bh, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
    df["p_value_bh"] = p_bh
    df["reject_bh_05"] = p_bh <= 0.05
    df.to_parquet(ART / "scan_v5_corrected.parquet")
    print(f"    Bonferroni reject: {int(df.reject_bonf_05.sum()):,}")
    print(f"    BH-FDR reject: {int(df.reject_bh_05.sum()):,}")
    surv = df[df.reject_bonf_05 & (df.n_events >= 30) & (df.p_conditional >= 0.80)]
    print(f"    survivors (Bonf & n>=30 & p_cond>=0.80): {len(surv):,}")

    # Print top by p_conditional
    surv = surv.copy()
    surv["uplift"] = surv.p_conditional - surv.p_baseline
    surv["half_life_d"] = surv.K.map(lambda k: half_life(k)*4/24)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.float_format","{:.4g}".format)
    print("\nTop 20 by p_conditional (n>=30, Bonf-pass):")
    print(surv.sort_values("p_conditional", ascending=False).head(20)[
        ["K","half_life_d","PP","UP","X","n_events","p_conditional","p_baseline","uplift","p_value_bonferroni"]
    ].to_string(index=False))
    print("\nTop 20 by uplift:")
    print(surv.sort_values("uplift", ascending=False).head(20)[
        ["K","half_life_d","PP","UP","X","n_events","p_conditional","p_baseline","uplift","p_value_bonferroni"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
