"""Hansen's SPA (2005), efficient direct implementation.

Reuses one stationary-block-bootstrap loop to produce, for every candidate c:
  dbar_c        = mean(perf[:, c])
  omega_c^2     = bootstrap variance estimate of sqrt(T)*dbar_c
  dbar_star_b,c = bootstrap-sample means

Statistics (Hansen 2005):
  studentized per-candidate z_c = sqrt(T) * dbar_c / omega_c
  T_SPA = max(0, max_c z_c)

Three recentering schemes for the bootstrap null distribution:
  consistent : include candidate c in the max iff dbar_c >= -sqrt(omega_c^2/T) * sqrt(2 loglog T)
  upper      : include all candidates (no exclusion) -- conservative, ~ studentized White RC
  lower      : include only candidates with dbar_c >= 0 -- anti-conservative

  bootstrap stat for scheme S:
    T_SPA*_b = max(0, max_{c in set_S} sqrt(T)*(dbar_star_b,c - dbar_c)/omega_c)
  p_value_S = mean(T_SPA*_b >= T_SPA)

Also recomputes White's Reality Check (non-studentized) from the same draws.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def stationary_idx(T: int, block_mean: float, rng: np.random.Generator) -> np.ndarray:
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


def main():
    perf = np.load(ART / "perf_matrix.npy").astype(np.float64)
    T, K = perf.shape
    print(f"perf shape: T={T}, K={K}")

    scan = pd.read_parquet(ART / "scan_v4_entry_corrected.parquet")
    cand = scan[scan.n_events >= 30].sort_values("p_value_raw").head(K).reset_index(drop=True)

    dbar = perf.mean(axis=0)                     # (K,)
    sqrtT = np.sqrt(T)

    n_boot = 3000
    block_mean = 12.0
    rng = np.random.default_rng(42)

    print(f"Running {n_boot} stationary-bootstrap reps (block mean {block_mean})...")
    dbar_star = np.empty((n_boot, K), dtype=np.float64)
    t0 = time.time()
    for b in range(n_boot):
        idx = stationary_idx(T, block_mean, rng)
        dbar_star[b] = perf[idx].mean(axis=0)
        if (b + 1) % 500 == 0:
            print(f"  {b+1}/{n_boot}  elapsed {time.time()-t0:.1f}s")

    # Bootstrap variance estimate of sqrt(T)*dbar_c  -> omega_c^2
    centered = dbar_star - dbar[None, :]          # (B, K)
    omega2 = T * centered.var(axis=0, ddof=1)     # (K,)
    omega = np.sqrt(np.maximum(omega2, 1e-12))

    # ---- White's Reality Check (non-studentized) ----
    V_obs = sqrtT * dbar.max()
    V_boot = sqrtT * centered.max(axis=1)         # (B,)
    p_wrc = (1 + (V_boot >= V_obs).sum()) / (1 + n_boot)

    # ---- Hansen's SPA (studentized) ----
    z = sqrtT * dbar / omega                      # (K,)
    T_spa = max(0.0, float(z.max()))

    # bootstrap studentized increments
    Z_star = sqrtT * centered / omega[None, :]    # (B, K)

    loglogT = np.log(np.log(T))
    thr = -np.sqrt(omega2 / T) * np.sqrt(2.0 * loglogT)   # consistent threshold on dbar_c

    schemes = {}
    # consistent: include c iff dbar_c >= thr_c
    mask_cons = dbar >= thr
    # upper: include all
    mask_up = np.ones(K, dtype=bool)
    # lower: include c iff dbar_c >= 0
    mask_low = dbar >= 0.0

    for name, mask in [("consistent", mask_cons), ("upper", mask_up), ("lower", mask_low)]:
        if mask.sum() == 0:
            schemes[name] = float("nan")
            continue
        Zb = Z_star[:, mask]                       # (B, n_in)
        T_star = np.maximum(0.0, Zb.max(axis=1))   # (B,)
        p = (1 + (T_star >= T_spa).sum()) / (1 + n_boot)
        schemes[name] = float(p)

    print()
    print("=" * 60)
    print("WHITE'S REALITY CHECK (recomputed, non-studentized)")
    print("=" * 60)
    print(f"  V_observed         = {V_obs:.4f}")
    print(f"  V_boot 95th pctile = {np.percentile(V_boot,95):.4f}")
    print(f"  V_boot 99th pctile = {np.percentile(V_boot,99):.4f}")
    print(f"  White's RC p-value = {p_wrc:.4f}")
    print()
    print("=" * 60)
    print("HANSEN'S SPA (studentized)")
    print("=" * 60)
    print(f"  T_SPA observed     = {T_spa:.4f}")
    print(f"  candidates in 'consistent' set: {mask_cons.sum()}/{K}")
    print(f"  candidates in 'lower' set:      {mask_low.sum()}/{K}")
    print(f"  SPA p-value consistent = {schemes['consistent']:.4f}  (Hansen preferred)")
    print(f"  SPA p-value upper      = {schemes['upper']:.4f}  (conservative)")
    print(f"  SPA p-value lower      = {schemes['lower']:.4f}  (anti-conservative)")
    print()
    pc = schemes["consistent"]
    if pc <= 0.001: verdict = "REJECT H0 at alpha=0.001 - very strong evidence"
    elif pc <= 0.01: verdict = "REJECT H0 at alpha=0.01 - strong evidence"
    elif pc <= 0.05: verdict = "REJECT H0 at alpha=0.05"
    else: verdict = "FAIL TO REJECT H0 at alpha=0.05"
    print(f"  VERDICT (consistent): {verdict}")

    # best cell
    best = int(dbar.argmax())
    r = cand.iloc[best]
    print()
    print(f"Best cell by mean(d_c): N={int(r.N)//6}d, PP={r.PP}%, UP={r.UP}%, X={int(r.X)*4}h, "
          f"n={int(r.n_events)}, p_cond={r.p_conditional:.3f}, uplift={r.p_conditional-r.p_baseline:.3f}")
    best_stud = int(z.argmax())
    rs = cand.iloc[best_stud]
    print(f"Best cell by studentized z: N={int(rs.N)//6}d, PP={rs.PP}%, UP={rs.UP}%, X={int(rs.X)*4}h, "
          f"n={int(rs.n_events)}, p_cond={rs.p_conditional:.3f}, uplift={rs.p_conditional-rs.p_baseline:.3f}")

    with open(ART / "wrc_spa_results.txt", "w") as f:
        f.write(f"T={T} K={K} n_boot={n_boot} block_mean={block_mean}\n")
        f.write(f"White RC: V_obs={V_obs:.4f} p={p_wrc:.4f}\n")
        f.write(f"SPA T_obs={T_spa:.4f}\n")
        f.write(f"SPA consistent p={schemes['consistent']:.4f}\n")
        f.write(f"SPA upper p={schemes['upper']:.4f}\n")
        f.write(f"SPA lower p={schemes['lower']:.4f}\n")
        f.write(f"verdict: {verdict}\n")
    print("\nSaved artifacts/wrc_spa_results.txt")


if __name__ == "__main__":
    main()
