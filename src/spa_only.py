"""Run only Hansen's SPA from the saved performance matrix. Avoid unicode bug."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, "src")

ART = Path(__file__).resolve().parent.parent / "artifacts"


def main():
    perf = np.load(ART / "perf_matrix.npy")
    print(f"Loaded perf shape {perf.shape}, dtype {perf.dtype}")
    # Rebuild candidates same way reality_check.py did
    scan = pd.read_parquet(ART / "scan_v4_entry_corrected.parquet")
    cand_pool = scan[scan.n_events >= 30].copy()
    cand = cand_pool.sort_values("p_value_raw").head(2000).reset_index(drop=True)
    cand.to_parquet(ART / "rc_candidates.parquet")
    print(f"Candidates: {len(cand)}")

    print("\n=== HANSEN'S SPA ===")
    from arch.bootstrap import SPA
    T, K = perf.shape
    bench = pd.Series(np.zeros(T))
    models = pd.DataFrame(perf.astype(np.float64))
    t0 = time.time()
    spa = SPA(bench, models, reps=2000, block_size=12, seed=42,
              bootstrap="stationary", nested=False, studentize=True)
    spa.compute()
    elapsed = time.time() - t0
    print(f"SPA computed in {elapsed:.1f}s (2000 reps, K={K} candidates, T={T} bars)")
    print(f"\nSPA p-values:")
    print(f"  consistent  = {spa.pvalues['consistent']:.4f}   (Hansen's preferred)")
    print(f"  upper       = {spa.pvalues['upper']:.4f}        (conservative)")
    print(f"  lower       = {spa.pvalues['lower']:.4f}        (anti-conservative)")
    pv = spa.pvalues["consistent"]
    if pv <= 0.001: verdict = "REJECT H0 at alpha=0.001 - very strong"
    elif pv <= 0.01: verdict = "REJECT H0 at alpha=0.01 - strong"
    elif pv <= 0.05: verdict = "REJECT H0 at alpha=0.05"
    else: verdict = "FAIL TO REJECT H0 at alpha=0.05"
    print(f"  -> {verdict}")

    # Best cell by performance mean
    means = perf.mean(axis=0)
    best_idx = int(means.argmax())
    print(f"\nBest cell by mean(d_c):")
    row = cand.iloc[best_idx]
    print(f"  N={int(row.N)} ({int(row.N)//6} days)")
    print(f"  PP={row.PP}%")
    print(f"  UP={row.UP}%")
    print(f"  X={int(row.X)} ({int(row.X)*4} hours)")
    print(f"  n_events = {int(row.n_events)}")
    print(f"  p_conditional = {row.p_conditional:.4f}")
    print(f"  p_baseline = {row.p_baseline:.4f}")
    print(f"  uplift = {row.p_conditional - row.p_baseline:.4f}")
    print(f"  bonferroni p (v4 scan) = {row.p_value_bonferroni:.4e}")

    # Top-5 cells by performance
    top5_idx = means.argsort()[-5:][::-1]
    print(f"\nTop-5 cells by mean d_c:")
    for i, idx in enumerate(top5_idx):
        r = cand.iloc[idx]
        print(f"  #{i+1}: N={int(r.N)//6}d, PP={r.PP}%, UP={r.UP}%, X={int(r.X)*4}h, "
              f"n={int(r.n_events)}, p_cond={r.p_conditional:.3f}, uplift={r.p_conditional-r.p_baseline:.3f}, "
              f"mean_d={means[idx]:.4f}")

    # Where does the v4 winner cell rank?
    # v4 winner: N=42, PP=9.0, UP=1.0, X=6
    v4_mask = (cand.N == 42) & (cand.PP == 9.0) & (cand.UP == 1.0) & (cand.X == 6)
    if v4_mask.any():
        v4_idx = cand[v4_mask].index[0]
        print(f"\nv4 winner cell (N=7d, PP=9%, UP=1%, X=24h) rank in top-2000:")
        v4_mean = means[v4_idx]
        rank = (means > v4_mean).sum() + 1
        print(f"  rank {rank} of {K} by mean(d_c). mean_d_v4 = {v4_mean:.5f}")
    else:
        print(f"\nNote: v4 winner cell not in top-2000 by raw p-value (it has fewer events)")

    # Save
    with open(ART / "spa_results.txt", "w") as f:
        f.write(f"Hansen SPA results, 2000 reps\n")
        f.write(f"T={T}, K={K} candidates\n")
        f.write(f"p_consistent = {spa.pvalues['consistent']:.4f}\n")
        f.write(f"p_upper = {spa.pvalues['upper']:.4f}\n")
        f.write(f"p_lower = {spa.pvalues['lower']:.4f}\n")
        f.write(f"verdict: {verdict}\n")
    print("\nSaved to artifacts/spa_results.txt")


if __name__ == "__main__":
    main()
