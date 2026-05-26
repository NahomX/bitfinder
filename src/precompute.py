"""Precompute layer: SP[N,t], max_recovery[t,k], min_trough[t,k], baseline CDF."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def build_sp_matrix(close: np.ndarray, N_grid: list[int]) -> np.ndarray:
    """SP[i, t] = mean(close[t-N_i : t]), strictly trailing (excludes bar t).
    First N_i bars for each row are NaN."""
    T = len(close)
    out = np.full((len(N_grid), T), np.nan)
    csum = np.concatenate([[0.0], np.cumsum(close, dtype=np.float64)])
    for i, N in enumerate(N_grid):
        if N >= T:
            continue
        # mean(close[t-N : t]) = (csum[t] - csum[t-N]) / N for t >= N
        idx = np.arange(N, T)
        out[i, idx] = (csum[idx] - csum[idx - N]) / N
    return out


def build_recovery_tensor(close: np.ndarray, X_max: int) -> tuple[np.ndarray, np.ndarray]:
    """max_recovery[t, k] = max(close[t+1 : t+k+2]) / close[t], horizon = k+1.
    min_trough[t, k]   = min(close[t+1 : t+k+2]) / close[t].
    NaN where the window extends past data end."""
    from numpy.lib.stride_tricks import sliding_window_view
    T = len(close)
    max_rec = np.full((T, X_max), np.nan)
    min_tro = np.full((T, X_max), np.nan)
    for k in range(X_max):
        horizon = k + 1
        end = T - horizon  # valid t in [0, end)
        if end <= 0:
            continue
        sw = sliding_window_view(close[1:], window_shape=horizon)  # rows: close[i+1 : i+1+horizon]
        max_rec[:end, k] = sw[:end].max(axis=1) / close[:end]
        min_tro[:end, k] = sw[:end].min(axis=1) / close[:end]
    return max_rec, min_tro


def build_baseline_cdf(close: np.ndarray, X_grid: list[int], UP_grid: list[float], max_rec: np.ndarray) -> np.ndarray:
    """baseline[i, j] = P(max(close[t+1 : t+X_i+1])/close[t] >= 1 + UP_j/100), over all valid t.
    Returns array of shape (len(X_grid), len(UP_grid))."""
    T = len(close)
    out = np.zeros((len(X_grid), len(UP_grid)))
    for i, X in enumerate(X_grid):
        col = max_rec[:T - X, X - 1]
        for j, UP in enumerate(UP_grid):
            thresh = 1 + UP / 100.0
            out[i, j] = float((col >= thresh).mean())
    return out


def precompute_all(close: np.ndarray, N_grid, PP_grid, UP_grid, X_grid):
    X_max = max(X_grid)
    sp = build_sp_matrix(close, N_grid)
    max_rec, min_tro = build_recovery_tensor(close, X_max)
    baseline = build_baseline_cdf(close, X_grid, UP_grid, max_rec)
    return sp, max_rec, min_tro, baseline


if __name__ == "__main__":
    import json
    df = pd.read_csv(ART / "btc_ohlcv.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    close = df["close"].to_numpy()
    N_grid = [7, 30, 90]
    PP_grid = [2, 4, 6, 8, 10, 12, 14, 16, 18]
    UP_grid = [3, 5, 10]
    X_grid = [1, 3, 7, 21]
    sp, max_rec, min_tro, baseline = precompute_all(close, N_grid, PP_grid, UP_grid, X_grid)
    np.savez_compressed(
        ART / "precompute.npz",
        sp=sp, max_rec=max_rec, min_tro=min_tro, baseline=baseline,
        N_grid=np.array(N_grid), PP_grid=np.array(PP_grid),
        UP_grid=np.array(UP_grid), X_grid=np.array(X_grid),
        close=close, dates=df["date"].astype(str).to_numpy(),
    )
    print(f"sp shape {sp.shape}, max_rec shape {max_rec.shape}, baseline shape {baseline.shape}")
    print(f"baseline P(max return >= UP within X) where rows=X, cols=UP:")
    print(pd.DataFrame(baseline, index=[f"X={x}" for x in X_grid], columns=[f"UP={u}%" for u in UP_grid]).round(4))
