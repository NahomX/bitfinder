"""End-to-end v3 run: precompute -> events -> scan -> corrections.
Reuses 4h modules but swaps the grid for grid_v3.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def main():
    from grid_v3 import N_GRID, PP_GRID, UP_GRID, X_GRID, GRID_SIZE
    from precompute_4h import build_sp_matrix, build_recovery_tensor, build_baseline_trough_to_max, build_baseline_cdf
    from events_4h import detect_drop_events
    from scan_4h import run_grid as scan_run_grid
    from correct_4h import apply_corrections

    df = pd.read_csv(ART / "btc_4h.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    close = df["close"].to_numpy().astype(float)
    print(f"T = {len(close)} 4h bars, span {df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}")
    print(f"Grid: {len(N_GRID)} N x {len(PP_GRID)} PP x {len(UP_GRID)} UP x {len(X_GRID)} X = {GRID_SIZE:,} cells")
    print(f"Bonferroni per-test threshold @ alpha=0.05 = {0.05/GRID_SIZE:.2e}")

    X_max = max(X_GRID)
    print("\n[1/5] building SP matrix...")
    t0 = time.time()
    sp = build_sp_matrix(close, N_GRID)
    print(f"     SP shape {sp.shape}, elapsed {time.time()-t0:.1f}s")

    print("[2/5] building recovery tensor...")
    t0 = time.time()
    max_rec, min_tro = build_recovery_tensor(close, X_max)
    print(f"     recovery {max_rec.shape}, elapsed {time.time()-t0:.1f}s")

    print("[3/5] building trough-to-max baseline (apples-to-apples)...")
    t0 = time.time()
    baseline_t2m = build_baseline_trough_to_max(close, X_GRID, UP_GRID)
    print(f"     baseline_t2m shape {baseline_t2m.shape}, elapsed {time.time()-t0:.1f}s")

    np.savez_compressed(
        ART / "precompute_v3.npz",
        close=close, timestamp=df["timestamp"].astype(str).to_numpy(),
        sp=sp, max_rec=max_rec, min_tro=min_tro,
        baseline_t2m=baseline_t2m,
        N_grid=np.array(N_GRID), PP_grid=np.array(PP_GRID),
        UP_grid=np.array(UP_GRID), X_grid=np.array(X_GRID),
    )

    print("[4/5] running scan...")
    t0 = time.time()
    scan = scan_run_grid(close, sp, N_GRID, PP_GRID, UP_GRID, X_GRID, baseline_t2m)
    print(f"     scan rows {len(scan)}, elapsed {time.time()-t0:.1f}s")
    scan.to_parquet(ART / "scan_v3.parquet")

    print("[5/5] applying Bonferroni + BH corrections...")
    t0 = time.time()
    scan = apply_corrections(scan, alpha=0.05)
    scan.to_parquet(ART / "scan_v3_corrected.parquet")
    n_bonf = int(scan["reject_bonf_05"].sum())
    n_bh = int(scan["reject_bh_05"].sum())
    survivors = scan[scan["reject_bonf_05"] & (scan["n_events"] >= 30) & (scan["p_conditional"] >= 0.80)]
    print(f"     Bonferroni reject @ 0.05: {n_bonf:,}")
    print(f"     BH-FDR reject @ 0.05: {n_bh:,}")
    print(f"     survivors (Bonf & n>=30 & p_cond>=0.80): {len(survivors):,}")
    print(f"     elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
