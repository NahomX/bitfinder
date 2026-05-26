"""Multiple-hypothesis corrections and block bootstrap CIs."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.stats.multitest import multipletests

ART = Path(__file__).resolve().parent.parent / "artifacts"


def apply_corrections(scan_df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    df = scan_df.copy()
    pvals = df["p_value_raw"].fillna(1.0).to_numpy()
    n = len(pvals)
    # Bonferroni
    bonf = np.minimum(pvals * n, 1.0)
    df["p_value_bonferroni"] = bonf
    df["reject_bonf_05"] = bonf <= alpha
    # Benjamini-Hochberg FDR
    reject_bh, p_bh, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    df["p_value_bh"] = p_bh
    df["reject_bh_05"] = reject_bh
    return df


def stationary_bootstrap_indices(T: int, block_mean: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap: geometric block lengths with mean = block_mean."""
    p = 1.0 / block_mean
    idx = np.empty(T, dtype=np.int64)
    i = 0
    while i < T:
        start = int(rng.integers(0, T))
        while i < T:
            idx[i] = start % T
            i += 1
            if rng.random() < p:
                break
            start += 1
    return idx


def bootstrap_event_ci(close: np.ndarray, sp_row: np.ndarray, PP: float, X: int, UP: float,
                       n_iter: int = 1000, block_mean: float = 10.0, seed: int = 0) -> tuple[float, float, float]:
    """Block bootstrap of the conditional probability: resample bar indices to form a
    synthetic price path's event-bounce evaluation. We resample event indices that
    actually fired on the real data, using the stationary-block scheme on the event
    series. This is a coarse approximation but matches G3's intent."""
    from events import detect_drop_events
    from scan import event_bounce_matrix
    events = detect_drop_events(close, sp_row, PP)
    if len(events) == 0:
        return float("nan"), float("nan"), float("nan")
    bm = event_bounce_matrix(close, events, X)
    col = bm[:, X - 1]
    valid = ~np.isnan(col)
    succ = (col[valid] >= UP / 100.0).astype(np.int64)
    n = len(succ)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(succ.mean())
    boot = np.empty(n_iter)
    for b in range(n_iter):
        idx = stationary_bootstrap_indices(n, block_mean, rng)
        boot[b] = succ[idx].mean()
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return point, lo, hi


if __name__ == "__main__":
    df = pd.read_parquet(ART / "scan_results.parquet")
    df = apply_corrections(df, alpha=0.05)
    df.to_parquet(ART / "scan_results_corrected.parquet")
    n_total = len(df)
    n_bonf = int(df["reject_bonf_05"].sum())
    n_bh = int(df["reject_bh_05"].sum())
    print(f"total cells: {n_total}")
    print(f"reject Bonferroni alpha=0.05: {n_bonf}")
    print(f"reject Benjamini-Hochberg alpha=0.05: {n_bh}")
    survivors = df[df["reject_bonf_05"] & (df["n_events"] >= 30) & (df["p_conditional"] >= 0.80)]
    print(f"\nSurvivors (Bonferroni & n>=30 & p_cond>=0.80): {len(survivors)}")
    cols = ["N","PP","UP","X","n_events","p_conditional","p_baseline","p_value_raw","p_value_bonferroni","p_value_bh"]
    print(survivors[cols].sort_values("p_value_bonferroni").to_string(index=False))
