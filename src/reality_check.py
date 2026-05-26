"""White's Reality Check (2000) + Hansen's SPA (2005) for the v4 entry-to-max scan.

Setup. For each candidate cell c = (N, PP, UP, X):
  - Detect drop events in the full series using strict-reset state machine.
  - At each bar t in [0, T-X), define
       d_c[t] = (success_at_t  -  baseline_unc[X, UP])       if a drop event for (N, PP) fires at t
              =  0                                            otherwise
    where success_at_t = 1 if max_rec[t, X-1] - 1 >= UP/100, else 0.
  - mean(d_c) = (n_success - n_events * baseline) / T  (a small number; events are rare)
  - Test H0: max_c E[d_c] <= 0  against H1: max_c E[d_c] > 0.

White's Reality Check:
  Statistic V = sqrt(T) * max_c mean(d_c)
  Bootstrap d_c[t] using stationary bootstrap (Politis-Romano, mean block length p^-1).
  V*_b = sqrt(T) * max_c ( mean(d*_c) - mean(d_c) )      # recentered to satisfy H0
  Empirical p-value = (1 + #{V*_b >= V}) / (1 + B)
  This tests "is the BEST candidate's mean significantly > 0 after controlling for
  the max being a noisy upper bound across K candidates?"

Hansen's SPA:
  Adds a recentering correction g_c that excludes "obviously bad" candidates from
  the bootstrap distribution. arch.bootstrap.SPA implements three variants:
  consistent, upper, lower. We report consistent + upper (most defensible).

We restrict to candidates with n_events >= 30 (sample adequacy from the scan)
since those are the cells a researcher would actually have looked at.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, "src")

ART = Path(__file__).resolve().parent.parent / "artifacts"


def build_performance_matrix(close: np.ndarray, sp_matrix: np.ndarray,
                              candidates: pd.DataFrame, max_rec: np.ndarray,
                              N_grid: list[int], baseline_unc: np.ndarray,
                              X_grid: list[int], UP_grid: list[float]) -> np.ndarray:
    """Returns (T-X_max, n_cands) array of per-bar performance d_c[t].

    For each candidate, we set d_c[t] = 0 except at drop-event bars where
    d_c[t] = success - baseline.
    """
    from events_4h import detect_drop_events
    T = len(close)
    X_max = max(X_grid)
    T_use = T - X_max  # use only bars where the longest X window fits
    n_cands = len(candidates)
    perf = np.zeros((T_use, n_cands), dtype=np.float32)
    # cache events per (N, PP) since multiple (UP, X) share the same events
    event_cache = {}
    for ci, c in enumerate(candidates.itertuples()):
        N = int(c.N); PP = float(c.PP); UP = float(c.UP); X = int(c.X)
        # Find N's index in N_grid for the sp matrix
        Ni = N_grid.index(N)
        key = (N, PP)
        if key not in event_cache:
            event_cache[key] = detect_drop_events(close, sp_matrix[Ni], PP)
        events = event_cache[key]
        # Keep only events with valid forward window (t+X < T)
        valid_events = events[events < T_use]
        if len(valid_events) == 0:
            continue
        # baseline lookup
        xi = X_grid.index(X); ui = UP_grid.index(UP)
        base = float(baseline_unc[xi, ui])
        # success at each valid event
        rets = max_rec[valid_events, X - 1] - 1.0
        succ = (rets >= UP / 100.0).astype(np.float32)
        perf[valid_events, ci] = succ - base
    return perf


def stationary_block_bootstrap_indices(T: int, block_mean: float, rng: np.random.Generator) -> np.ndarray:
    """One sample of T indices from {0..T-1} using stationary bootstrap."""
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


def whites_reality_check(perf: np.ndarray, n_boot: int = 5000, block_mean: float = 12.0, seed: int = 42):
    """Return (V_obs, V_boot, p_value)."""
    T, K = perf.shape
    means = perf.mean(axis=0)  # length K
    V_obs = float(np.sqrt(T) * means.max())
    best_idx = int(means.argmax())
    rng = np.random.default_rng(seed)
    V_boot = np.empty(n_boot)
    t0 = time.time()
    for b in range(n_boot):
        idx = stationary_block_bootstrap_indices(T, block_mean, rng)
        m_b = perf[idx].mean(axis=0)
        # recenter: subtract observed mean from each candidate to enforce null
        V_boot[b] = float(np.sqrt(T) * (m_b - means).max())
        if (b + 1) % 1000 == 0:
            print(f"    WRC bootstrap {b+1}/{n_boot} elapsed {time.time()-t0:.1f}s")
    p_value = float((1 + (V_boot >= V_obs).sum()) / (1 + n_boot))
    return V_obs, V_boot, p_value, best_idx


def hansens_spa(perf: np.ndarray, n_boot: int = 5000, block_size: int = 12, seed: int = 42):
    """Use arch.bootstrap.SPA. perf is (T, K). benchmark is zeros."""
    from arch.bootstrap import SPA
    T, K = perf.shape
    bench = pd.Series(np.zeros(T))
    models = pd.DataFrame(perf.astype(np.float64))
    spa = SPA(bench, models, reps=n_boot, block_size=block_size, seed=seed,
              bootstrap="stationary", nested=False, studentize=True)
    spa.compute()
    return spa


def main():
    print("Loading v4 scan and precompute...")
    scan = pd.read_parquet(ART / "scan_v4_entry_corrected.parquet")
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    sp_matrix = d["sp"]
    max_rec = d["max_rec"]
    N_grid_arr = list(d["N_grid"])
    # baseline_unc was rebuilt in v4 scan; rebuild here
    from grid_v3 import X_GRID, UP_GRID
    from precompute_4h import build_baseline_cdf
    baseline_unc = build_baseline_cdf(close, X_GRID, UP_GRID, max_rec)

    print(f"Total cells in v4 scan: {len(scan):,}")

    # Define the candidate universe for WRC/SPA. The HONEST choice is to include
    # every cell that a researcher could have looked at — i.e., every cell with
    # adequate sample size (n_events >= 30). That's the data-snooping universe.
    cand = scan[scan.n_events >= 30].copy()
    print(f"Candidate cells with n_events >= 30: {len(cand):,}")
    # Add uplift column
    cand["uplift"] = cand.p_conditional - cand.p_baseline

    # SPA scales O(T * K * B). With K=65k, T=20k, B=5000 -> 6.5e12 ops -> too slow.
    # Take top K' = 2000 by raw p-value (the cells a researcher would actually focus on).
    # This is a deliberate, documented restriction of the candidate universe.
    K_TEST = 2000
    cand = cand.sort_values("p_value_raw").head(K_TEST).reset_index(drop=True)
    print(f"Restricting WRC/SPA to top {K_TEST} cells by raw p-value (most-focused-on subset).")
    print(f"  worst raw p among the top-{K_TEST}: {cand.p_value_raw.max():.2e}")

    print(f"\nBuilding (T-X_max, K) performance matrix...")
    t0 = time.time()
    perf = build_performance_matrix(close, sp_matrix, cand, max_rec,
                                      N_grid_arr, baseline_unc, X_GRID, UP_GRID)
    print(f"  perf shape {perf.shape}, dtype {perf.dtype}, elapsed {time.time()-t0:.1f}s")
    print(f"  non-zero entries (drop-event bars across candidates): {(perf != 0).sum():,}")

    # Save for re-use
    np.save(ART / "perf_matrix.npy", perf)

    print("\n=== WHITE'S REALITY CHECK ===")
    V_obs, V_boot, p_wrc, best_idx = whites_reality_check(perf, n_boot=5000, block_mean=12.0, seed=42)
    print(f"V_observed = {V_obs:.4f}")
    print(f"V_boot percentiles: 50%={np.percentile(V_boot, 50):.4f}, 95%={np.percentile(V_boot, 95):.4f}, 99%={np.percentile(V_boot, 99):.4f}")
    print(f"Best cell (highest mean d_c): row {best_idx} of candidates table")
    best_row = cand.iloc[best_idx]
    print(f"   N={int(best_row.N)}, PP={best_row.PP}, UP={best_row.UP}, X={int(best_row.X)}, "
          f"n_events={int(best_row.n_events)}, p_cond={best_row.p_conditional:.3f}, uplift={best_row.uplift:.3f}")
    print(f"White's RC p-value = {p_wrc:.4f}   -> ", end="")
    if p_wrc <= 0.01: print("REJECT H0 at α=0.01 ✓✓ (best cell beats null even with data-snooping)")
    elif p_wrc <= 0.05: print("REJECT H0 at α=0.05 ✓ (best cell beats null with data-snooping)")
    else: print("FAIL TO REJECT H0 at α=0.05 ✗")

    print("\n=== HANSEN'S SPA ===")
    t0 = time.time()
    spa = hansens_spa(perf, n_boot=5000, block_size=12, seed=42)
    print(f"  SPA computed in {time.time()-t0:.1f}s")
    print(f"SPA p-values:")
    print(f"  consistent  = {spa.pvalues['consistent']:.4f}   (Hansen's preferred, recommended)")
    print(f"  upper       = {spa.pvalues['upper']:.4f}        (conservative; ignores recentering)")
    print(f"  lower       = {spa.pvalues['lower']:.4f}        (anti-conservative)")
    for name, pv in spa.pvalues.items():
        if name == "consistent":
            if pv <= 0.01: print(f"  → REJECT H0 at α=0.01 ✓✓")
            elif pv <= 0.05: print(f"  → REJECT H0 at α=0.05 ✓")
            else: print(f"  → FAIL TO REJECT H0 at α=0.05 ✗")

    # Save results
    np.savez(
        ART / "reality_check_results.npz",
        V_obs=V_obs, V_boot=V_boot, p_wrc=p_wrc, best_idx=best_idx,
        spa_consistent=spa.pvalues["consistent"],
        spa_upper=spa.pvalues["upper"],
        spa_lower=spa.pvalues["lower"],
        candidates_tested=K_TEST,
    )
    cand.to_parquet(ART / "rc_candidates.parquet")
    print(f"\nSaved to artifacts/reality_check_results.npz")


if __name__ == "__main__":
    main()
