"""Validate v3 candidates. Reuses validate_4h logic but with the v3 grid and explicit days labels."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def main():
    from grid_v3 import N_GRID, PP_GRID, UP_GRID, X_GRID, n_label, x_label
    from validate_4h import run_validation, pick_top_candidates

    scan = pd.read_parquet(ART / "scan_v3_corrected.parquet")
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    ts = d["timestamp"]
    print(f"data span: {ts[0]} .. {ts[-1]}  ({len(close)} 4h bars)")
    surv = scan[scan.reject_bonf_05 & (scan.n_events >= 30) & (scan.p_conditional >= 0.80)]
    print(f"survivors before validation: {len(surv):,}")
    cand = pick_top_candidates(scan, k_top=40)
    print(f"validating top {len(cand)} representative candidates...")
    val = run_validation(cand, close, ts, scan, grids=(list(N_GRID), list(PP_GRID), list(UP_GRID), list(X_GRID)))
    val["N_days"] = val["N"].map(lambda n: n // 6)  # since N is in 4h bars
    val["X_label"] = val["X"].map(x_label)
    val.to_parquet(ART / "validation_v3.parquet")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.float_format", "{:.4g}".format)
    cols = ["N_days","PP","UP","X_label","n_events_FULL","p_cond_FULL","p_baseline_FULL","uplift_FULL",
            "ci_lo","ci_hi","OOS_n","OOS_p_cond","OOS_uplift","OOS_in_FULL_CI",
            "R1_2017-2019_p_cond","R2_2020_2021Q3_p_cond","R3_2021Q4_present_p_cond","regime_pass_all",
            "nb_positive","nb_total","robust"]
    print(val[cols].to_string(index=False))
    print(f"\nrobust survivors: {int(val['robust'].sum())} of {len(val)}")
    if val['robust'].sum():
        print("\n=== ROBUST CELLS (pass everything) ===")
        print(val[val.robust][cols].sort_values('uplift_FULL', ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
