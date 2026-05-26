"""Full grid scan at 4h resolution.

Per (N, PP), build the event-bounce matrix bm[event_i, k] = trough-to-max bounce
within close[e : e+k+2] for horizon k+1. Then for each X in X_grid, slice column
k=X-1 and threshold against each UP.

Significance test: one-sided binomial vs trough-to-max baseline (apples-to-apples).
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binom

ART = Path(__file__).resolve().parent.parent / "artifacts"


def event_bounce_matrix_vec(close: np.ndarray, events: np.ndarray, X_max: int) -> np.ndarray:
    """Vectorized: for each event e, compute the trough-to-max bounce pct for each horizon k+1 in [1..X_max].
    Returns shape (n_events, X_max); NaN where the window extends past end of data."""
    T = len(close)
    n = len(events)
    if n == 0:
        return np.zeros((0, X_max))
    out = np.full((n, X_max), np.nan)
    # Build a (n, X_max+1) matrix of close[event_i + k] for k in 0..X_max, padded with NaN past end
    # Use take with bounds masking
    horizons = np.arange(X_max + 1)
    idx = events[:, None] + horizons[None, :]  # (n, X_max+1)
    valid = idx < T
    safe_idx = np.where(valid, idx, 0)
    win = close[safe_idx]
    win = np.where(valid, win, np.nan)
    # For each row i and horizon k (1..X_max), trough-to-max bounce within win[i, :k+1]
    # Vectorize the running cummin (from start) and running cummax (from each prefix's argmin to right end)
    # trough up to position k: cummin of win along axis=1
    cummin = np.minimum.accumulate(win, axis=1)
    # For each prefix length k+1, we want max(win[i, trough_pos:k+1]) where trough_pos is the argmin in win[i, :k+1].
    # Equivalent: for each i, for each k in [0..X_max], compute max(win[i, j:k+1]) / win[i, j] where j=argmin in [0..k].
    # Direct loop on k is O(X_max) per event but cheap; fully vectorize per event would need indexing tricks.
    # Faster vectorized: trough is global min in prefix => the "post-trough cummax" is the cummax over positions
    # from the trough forward. Compute argmin in each prefix in vectorized form.
    # We'll precompute argmin in prefix using a trick: cummin gives the values, but we need positions.
    # idx of min so far:
    pos_of_min = np.zeros((n, X_max + 1), dtype=np.int64)
    cur_min = win[:, 0].copy()
    cur_pos = np.zeros(n, dtype=np.int64)
    pos_of_min[:, 0] = 0
    for k in range(1, X_max + 1):
        is_new_min = win[:, k] < cur_min
        cur_pos = np.where(is_new_min, k, cur_pos)
        cur_min = np.where(is_new_min, win[:, k], cur_min)
        pos_of_min[:, k] = cur_pos
    # For each (i, k>=1), bounce = max(win[i, pos_of_min[i, k] : k+1]) / win[i, pos_of_min[i, k]] - 1
    # Build that vectorized: at each k, gather win values from pos_of_min[i, k] to k inclusive.
    # We'll loop over k (cheap; X_max iters, vectorized over events).
    for k in range(1, X_max + 1):
        pmin = pos_of_min[:, k]
        # build mask of [pmin, k] inclusive, max over those columns
        # We compute window max from each pmin to k using a per-event slice.
        # Loop over distinct values of pmin? Or simpler: gather slices via masking.
        # Mask construction: cols 0..X_max; True where col >= pmin and col <= k
        cols = np.arange(X_max + 1)[None, :]
        mask = (cols >= pmin[:, None]) & (cols <= k)
        masked = np.where(mask, win, -np.inf)
        max_after = masked.max(axis=1)
        trough_val = win[np.arange(n), pmin]
        bounce = max_after / trough_val - 1.0
        # NaN if any of the inputs were NaN (window past data end)
        bounce = np.where(np.isfinite(trough_val) & np.isfinite(max_after), bounce, np.nan)
        out[:, k - 1] = bounce
    return out


def run_grid(close: np.ndarray, sp: np.ndarray, N_grid, PP_grid, UP_grid, X_grid, baseline) -> pd.DataFrame:
    from events_4h import detect_drop_events
    rows = []
    X_max = max(X_grid)
    UP_arr = np.array(UP_grid) / 100.0
    t0 = time.time()
    for ni, N in enumerate(N_grid):
        sp_row = sp[ni]
        for PP in PP_grid:
            events = detect_drop_events(close, sp_row, float(PP))
            if len(events) == 0:
                for X in X_grid:
                    for UP in UP_grid:
                        rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0,
                                         p_conditional=float("nan"),
                                         p_baseline=float(baseline[X_grid.index(X), UP_grid.index(UP)]),
                                         p_value_raw=1.0,
                                         mean_bounce_pct=float("nan"),
                                         median_bounce_pct=float("nan")))
                continue
            bm = event_bounce_matrix_vec(close, events, X_max)  # (n_events, X_max)
            for xi, X in enumerate(X_grid):
                col = bm[:, X - 1]
                valid = ~np.isnan(col)
                n = int(valid.sum())
                if n == 0:
                    for ui, UP in enumerate(UP_grid):
                        rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0,
                                         p_conditional=float("nan"),
                                         p_baseline=float(baseline[xi, ui]),
                                         p_value_raw=1.0,
                                         mean_bounce_pct=float("nan"),
                                         median_bounce_pct=float("nan")))
                    continue
                vals = col[valid]
                # Vectorize success counting across all UPs
                succ_mat = vals[:, None] >= UP_arr[None, :]  # (n, len(UP_grid))
                k_succ = succ_mat.sum(axis=0)  # (len(UP_grid),)
                p_cond = k_succ / n
                # Vectorize p-values via scipy binom (one-sided greater)
                p_bases = baseline[xi]
                # P(K >= k_succ) = 1 - binom.cdf(k_succ - 1, n, p_base)
                p_vals = 1.0 - binom.cdf(k_succ - 1, n, p_bases)
                p_vals = np.clip(p_vals, 0.0, 1.0)
                mean_bounce = float(vals.mean())
                median_bounce = float(np.median(vals))
                for ui, UP in enumerate(UP_grid):
                    rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                     n_events=n, n_success=int(k_succ[ui]),
                                     p_conditional=float(p_cond[ui]),
                                     p_baseline=float(p_bases[ui]),
                                     p_value_raw=float(p_vals[ui]),
                                     mean_bounce_pct=mean_bounce,
                                     median_bounce_pct=median_bounce))
        if (ni + 1) % 2 == 0 or ni == len(N_grid) - 1:
            print(f"  scanned N={N} ({ni+1}/{len(N_grid)}), elapsed {time.time()-t0:.1f}s")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from grid_4h import N_GRID, PP_GRID, UP_GRID, X_GRID
    d = np.load(ART / "precompute_4h.npz", allow_pickle=True)
    close = d["close"].astype(float)
    sp = d["sp"]
    baseline = d["baseline_t2m"]  # apples-to-apples baseline
    print(f"Grid: {len(N_GRID)} N x {len(PP_GRID)} PP x {len(UP_GRID)} UP x {len(X_GRID)} X = {len(N_GRID)*len(PP_GRID)*len(UP_GRID)*len(X_GRID)} cells")
    t0 = time.time()
    df = run_grid(close, sp, N_GRID, PP_GRID, UP_GRID, X_GRID, baseline)
    print(f"scan done in {time.time()-t0:.1f}s. cells: {len(df)}")
    df.to_parquet(ART / "scan_4h.parquet")
    print(f"cells with n>=30: {(df['n_events']>=30).sum()}")
    print(f"cells with n>=30 and p_cond>=0.80: {((df['n_events']>=30) & (df['p_conditional']>=0.80)).sum()}")
