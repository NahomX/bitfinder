"""Apply Bonferroni and BH-FDR corrections to the 4h scan."""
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
    bonf = np.minimum(pvals * n, 1.0)
    df["p_value_bonferroni"] = bonf
    df["reject_bonf_05"] = bonf <= alpha
    reject_bh, p_bh, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    df["p_value_bh"] = p_bh
    df["reject_bh_05"] = reject_bh
    return df


if __name__ == "__main__":
    df = pd.read_parquet(ART / "scan_4h.parquet")
    df = apply_corrections(df, alpha=0.05)
    df.to_parquet(ART / "scan_4h_corrected.parquet")
    n_total = len(df)
    n_bonf = int(df["reject_bonf_05"].sum())
    n_bh = int(df["reject_bh_05"].sum())
    print(f"total cells: {n_total}")
    print(f"reject Bonferroni alpha=0.05 (per-cell threshold {0.05/n_total:.2e}): {n_bonf}")
    print(f"reject Benjamini-Hochberg alpha=0.05: {n_bh}")
    survivors = df[df["reject_bonf_05"] & (df["n_events"] >= 30) & (df["p_conditional"] >= 0.80)].copy()
    survivors["uplift"] = survivors["p_conditional"] - survivors["p_baseline"]
    print(f"\nSurvivors (Bonferroni & n>=30 & p_cond>=0.80): {len(survivors)}")
    cols = ["N","PP","UP","X","n_events","n_success","p_conditional","p_baseline","uplift",
            "p_value_raw","p_value_bonferroni","p_value_bh"]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", "{:.5g}".format)
    print("\nTop 30 by p_value_bonferroni:")
    print(survivors.sort_values("p_value_bonferroni")[cols].head(30).to_string(index=False))
    print("\nTop 30 by uplift (effect size):")
    print(survivors.sort_values("uplift", ascending=False)[cols].head(30).to_string(index=False))
    print("\nDistribution of survivor X (in 4h bars):")
    print(survivors.groupby("X").size())
    print("\nDistribution of survivor N (in 4h bars):")
    print(survivors.groupby("N").size())
