"""4h precompute: SP, recovery tensor, baseline CDF, event-window matrix builder."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view

ART = Path(__file__).resolve().parent.parent / "artifacts"


def build_sp_matrix(close: np.ndarray, N_grid: list[int]) -> np.ndarray:
    T = len(close)
    out = np.full((len(N_grid), T), np.nan)
    csum = np.concatenate([[0.0], np.cumsum(close, dtype=np.float64)])
    for i, N in enumerate(N_grid):
        if N >= T:
            continue
        idx = np.arange(N, T)
        out[i, idx] = (csum[idx] - csum[idx - N]) / N
    return out


def build_recovery_tensor(close: np.ndarray, X_max: int) -> tuple[np.ndarray, np.ndarray]:
    T = len(close)
    max_rec = np.full((T, X_max), np.nan)
    min_tro = np.full((T, X_max), np.nan)
    for k in range(X_max):
        horizon = k + 1
        end = T - horizon
        if end <= 0:
            continue
        sw = sliding_window_view(close[1:], window_shape=horizon)
        max_rec[:end, k] = sw[:end].max(axis=1) / close[:end]
        min_tro[:end, k] = sw[:end].min(axis=1) / close[:end]
    return max_rec, min_tro


def build_baseline_cdf(close: np.ndarray, X_grid: list[int], UP_grid: list[float], max_rec: np.ndarray) -> np.ndarray:
    T = len(close)
    out = np.zeros((len(X_grid), len(UP_grid)))
    for i, X in enumerate(X_grid):
        col = max_rec[:T - X, X - 1]
        for j, UP in enumerate(UP_grid):
            thresh = 1 + UP / 100.0
            out[i, j] = float((col >= thresh).mean())
    return out


def build_baseline_trough_to_max(close: np.ndarray, X_grid: list[int], UP_grid: list[float]) -> np.ndarray:
    """Stricter baseline that matches the conditional metric (trough-to-max within an X-window).
    For each bar t and each X, compute trough-to-max bounce within close[t:t+X+1] and check >= UP.
    """
    T = len(close)
    out = np.zeros((len(X_grid), len(UP_grid)))
    X_max = max(X_grid)
    # Build per-(t, X) trough-to-max bounce vector via a single pass.
    # Loop over t with stride; for speed, vectorize by computing on a sliding window matrix.
    for xi, X in enumerate(X_grid):
        win_len = X + 1
        end = T - X
        if end <= 0:
            continue
        sw = sliding_window_view(close, window_shape=win_len)[:end]  # shape (end, win_len)
        # for each row, trough idx, then max from trough to end
        trough_idx = sw.argmin(axis=1)
        # max from trough_idx[i] to end of row -> use reverse cummax
        rev = sw[:, ::-1]
        revcm = np.maximum.accumulate(rev, axis=1)
        cummax_from_pos = revcm[:, ::-1]  # cummax_from_pos[i, j] = max(sw[i, j:])
        max_after = cummax_from_pos[np.arange(end), trough_idx]
        trough_close = sw[np.arange(end), trough_idx]
        bounce = max_after / trough_close - 1.0
        for ui, UP in enumerate(UP_grid):
            out[xi, ui] = float((bounce >= UP / 100.0).mean())
    return out


if __name__ == "__main__":
    from grid_4h import N_GRID, PP_GRID, UP_GRID, X_GRID
    df = pd.read_csv(ART / "btc_4h.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    close = df["close"].to_numpy().astype(float)
    print(f"T={len(close)} 4h bars, span {df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}")
    X_max = max(X_GRID)
    print(f"building SP[{len(N_GRID)}, T]...")
    sp = build_sp_matrix(close, N_GRID)
    print(f"building recovery tensor (T={len(close)}, X_max={X_max})...")
    max_rec, min_tro = build_recovery_tensor(close, X_max)
    print(f"building unconditional baseline (max forward return)...")
    baseline_unc = build_baseline_cdf(close, X_GRID, UP_GRID, max_rec)
    print(f"building trough-to-max baseline (matches conditional metric)...")
    baseline_t2m = build_baseline_trough_to_max(close, X_GRID, UP_GRID)
    np.savez_compressed(
        ART / "precompute_4h.npz",
        close=close,
        timestamp=df["timestamp"].astype(str).to_numpy(),
        sp=sp, max_rec=max_rec, min_tro=min_tro,
        baseline_unc=baseline_unc,
        baseline_t2m=baseline_t2m,
        N_grid=np.array(N_GRID), PP_grid=np.array(PP_GRID),
        UP_grid=np.array(UP_GRID), X_grid=np.array(X_GRID),
    )
    print("\nUnconditional baseline P(max return >= UP within X):")
    print(pd.DataFrame(baseline_unc[:, ::4], index=[f"X={x}" for x in X_GRID],
                       columns=[f"UP={u}" for u in UP_GRID[::4]]).round(3))
    print("\nTrough-to-max baseline P(trough-to-max bounce >= UP within X):")
    print(pd.DataFrame(baseline_t2m[:, ::4], index=[f"X={x}" for x in X_GRID],
                       columns=[f"UP={u}" for u in UP_GRID[::4]]).round(3))
