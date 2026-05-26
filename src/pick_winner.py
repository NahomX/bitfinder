"""Validate the highest-conditional-probability cells (>=90% with adequate sample)
and pick THE single best resistance line, with the user's expected sentence form.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def main():
    from grid_v3 import N_GRID, PP_GRID, UP_GRID, X_GRID, x_label
    from validate_4h import run_validation

    scan = pd.read_parquet(ART / "scan_v3_corrected.parquet")
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    ts = d["timestamp"]

    # Build a candidate list:
    # 1) top 15 with p_cond >= 0.94 and n >= 30 and Bonferroni-significant
    # 2) top 15 with p_cond >= 0.90 and n >= 50 and Bonferroni-significant
    # 3) top 15 with p_cond >= 0.85 and n >= 100 and Bonferroni-significant
    base = scan[scan.reject_bonf_05].copy()
    base["uplift"] = base["p_conditional"] - base["p_baseline"]

    tier1 = base[(base.p_conditional >= 0.94) & (base.n_events >= 30)].sort_values("uplift", ascending=False).head(15)
    tier2 = base[(base.p_conditional >= 0.90) & (base.n_events >= 50)].sort_values("uplift", ascending=False).head(15)
    tier3 = base[(base.p_conditional >= 0.85) & (base.n_events >= 100)].sort_values("uplift", ascending=False).head(15)

    cand = pd.concat([tier1, tier2, tier3]).drop_duplicates(["N","PP","UP","X"])
    print(f"validating {len(cand)} candidates from 3 tiers (>=94%/n30, >=90%/n50, >=85%/n100)")

    val = run_validation(cand, close, ts, scan, grids=(list(N_GRID), list(PP_GRID), list(UP_GRID), list(X_GRID)))
    val["N_days"] = val["N"].astype(int) // 6
    val["X_label"] = val["X"].map(x_label)
    val.to_parquet(ART / "validation_winner.parquet")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.float_format", "{:.4g}".format)
    cols = ["N_days","PP","UP","X_label","n_events_FULL","p_cond_FULL","p_baseline_FULL","uplift_FULL",
            "ci_lo","ci_hi","OOS_n","OOS_p_cond","OOS_in_FULL_CI",
            "R1_2017-2019_p_cond","R2_2020_2021Q3_p_cond","R3_2021Q4_present_p_cond","regime_pass_all",
            "nb_positive","nb_total","robust"]
    print("\n=== ALL CANDIDATES ===")
    print(val[cols].sort_values("p_cond_FULL", ascending=False).to_string(index=False))

    print(f"\nrobust survivors: {int(val['robust'].sum())} of {len(val)}")
    if val['robust'].sum():
        print("\n=== ROBUST WINNERS (pass everything: Bonf + n>=30 + p_cond>=0.80 + OOS-in-CI + 3-regime + neighborhood) ===")
        rs = val[val.robust].sort_values("p_cond_FULL", ascending=False)
        print(rs[cols].to_string(index=False))


if __name__ == "__main__":
    main()
