"""Validate entry-to-max v4 candidates with bootstrap, OOS, regime, neighborhood.
Uses unconditional baseline (entry-to-max apples-to-apples).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binom

ART = Path(__file__).resolve().parent.parent / "artifacts"


def stationary_bootstrap_indices(n: int, block_mean: float, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / block_mean
    idx = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        start = int(rng.integers(0, n))
        while i < n:
            idx[i] = start % n
            i += 1
            if rng.random() < p:
                break
            start += 1
    return idx


def bootstrap_ci(succ: np.ndarray, n_iter=1000, block_mean=12.0, seed=42):
    rng = np.random.default_rng(seed)
    n = len(succ)
    boot = np.empty(n_iter)
    for b in range(n_iter):
        idx = stationary_bootstrap_indices(n, block_mean, rng)
        boot[b] = succ[idx].mean()
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def baseline_entry_to_max(close_window: np.ndarray, X: int, UP: float) -> float:
    """P(max forward return reaches UP% within X bars from any random entry)."""
    T = len(close_window)
    if T <= X:
        return float("nan")
    hits = 0; tot = 0
    for t in range(T - X):
        m = close_window[t + 1: t + X + 1].max()
        if m / close_window[t] - 1 >= UP / 100.0:
            hits += 1
        tot += 1
    return hits / tot if tot else float("nan")


def eval_cell_entry(close_window: np.ndarray, N: int, PP: float, UP: float, X: int, baseline: float):
    from precompute_4h import build_sp_matrix
    from events_4h import detect_drop_events
    sp_row = build_sp_matrix(close_window, [N])[0]
    events = detect_drop_events(close_window, sp_row, PP)
    if len(events) == 0:
        return dict(n_events=0, n_success=0, p_conditional=float("nan"), p_value=1.0, p_baseline=baseline,
                     succ_array=np.array([], dtype=int))
    T = len(close_window)
    succs = []
    for e in events:
        if e + X >= T:
            continue
        m = close_window[e + 1: e + X + 1].max()
        succs.append(1 if m / close_window[e] - 1 >= UP / 100.0 else 0)
    if not succs:
        return dict(n_events=0, n_success=0, p_conditional=float("nan"), p_value=1.0, p_baseline=baseline,
                     succ_array=np.array([], dtype=int))
    succ = np.array(succs, dtype=int)
    n = len(succ); k = int(succ.sum())
    pv = float(1.0 - binom.cdf(k - 1, n, baseline))
    return dict(n_events=n, n_success=k, p_conditional=k/n, p_value=max(0.0, min(1.0, pv)),
                p_baseline=baseline, succ_array=succ)


def neighborhood_count(scan_df, cell, N_grid, PP_grid, UP_grid, X_grid):
    from itertools import combinations
    Ni = N_grid.index(cell["N"]); PPi = PP_grid.index(cell["PP"])
    UPi = UP_grid.index(cell["UP"]); Xi = X_grid.index(cell["X"])
    coords = [Ni, PPi, UPi, Xi]
    grids = [N_grid, PP_grid, UP_grid, X_grid]
    pos = 0; tot = 0
    for a, b in combinations(range(4), 2):
        for da in [-1, 1]:
            for db in [-1, 1]:
                cc = list(coords)
                cc[a] += da; cc[b] += db
                if not all(0 <= cc[i] < len(grids[i]) for i in range(4)):
                    continue
                nN, nPP, nUP, nX = (grids[i][cc[i]] for i in range(4))
                row = scan_df[(scan_df.N == nN) & (scan_df.PP == nPP) & (scan_df.UP == nUP) & (scan_df.X == nX)]
                if not len(row): continue
                r = row.iloc[0]
                tot += 1
                if (r.p_conditional - r.p_baseline) >= 0.05 and r.n_events >= 10:
                    pos += 1
    return pos, tot


def run_validation(candidates: pd.DataFrame, close: np.ndarray, timestamps: np.ndarray, scan_df: pd.DataFrame,
                    N_grid, PP_grid, UP_grid, X_grid):
    ts = pd.to_datetime(timestamps)
    cutoff = int(len(close) * 0.80)
    is_close = close[:cutoff]; oos_close = close[cutoff:]
    mask_a = ts < pd.Timestamp("2020-01-01")
    mask_b = (ts >= pd.Timestamp("2020-01-01")) & (ts < pd.Timestamp("2021-11-01"))
    mask_c = ts >= pd.Timestamp("2021-11-01")
    regimes = {"R1": close[mask_a], "R2": close[mask_b], "R3": close[mask_c]}
    out = []
    for _, c in candidates.iterrows():
        N, PP, UP, X = int(c.N), float(c.PP), float(c.UP), int(c.X)
        row = {"N": N, "PP": PP, "UP": UP, "X": X,
               "n_events_FULL": int(c.n_events), "p_cond_FULL": float(c.p_conditional),
               "p_baseline_FULL": float(c.p_baseline),
               "uplift_FULL": float(c.p_conditional - c.p_baseline),
               "p_value_bonferroni": float(c.p_value_bonferroni)}
        full = eval_cell_entry(close, N, PP, UP, X, float(c.p_baseline))
        succ = full["succ_array"]
        if len(succ):
            lo, hi = bootstrap_ci(succ, n_iter=1000, block_mean=12.0, seed=42)
            row["ci_lo"], row["ci_hi"] = lo, hi
        else:
            row["ci_lo"], row["ci_hi"] = float("nan"), float("nan")
        base_is = baseline_entry_to_max(is_close, X, UP)
        is_r = eval_cell_entry(is_close, N, PP, UP, X, base_is)
        row.update({"IS_n": is_r["n_events"], "IS_p_cond": is_r["p_conditional"], "IS_baseline": base_is})
        base_oos = baseline_entry_to_max(oos_close, X, UP)
        oos_r = eval_cell_entry(oos_close, N, PP, UP, X, base_oos)
        row.update({"OOS_n": oos_r["n_events"], "OOS_p_cond": oos_r["p_conditional"],
                    "OOS_baseline": base_oos,
                    "OOS_uplift": (oos_r["p_conditional"] - base_oos) if not np.isnan(oos_r["p_conditional"]) else float("nan")})
        regime_ok = True
        for rn, cw in regimes.items():
            br = baseline_entry_to_max(cw, X, UP)
            rr = eval_cell_entry(cw, N, PP, UP, X, br)
            row[f"{rn}_n"] = rr["n_events"]; row[f"{rn}_p_cond"] = rr["p_conditional"]
            row[f"{rn}_p_value"] = rr["p_value"]
            row[f"{rn}_reject_05"] = bool(rr["p_value"] < 0.05) and rr["n_events"] >= 5
            if not row[f"{rn}_reject_05"]:
                regime_ok = False
        row["regime_pass_all"] = regime_ok
        pos, tot = neighborhood_count(scan_df, {"N": N, "PP": PP, "UP": UP, "X": X},
                                       N_grid, PP_grid, UP_grid, X_grid)
        row["nb_positive"] = pos; row["nb_total"] = tot
        row["nb_pass"] = pos >= max(1, tot // 2)
        row["robust"] = (
            (row["OOS_p_cond"] >= row["ci_lo"]) if not np.isnan(row["OOS_p_cond"]) else False
        ) and row["regime_pass_all"] and row["nb_pass"] and row["OOS_n"] >= 5
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    from grid_v3 import N_GRID, PP_GRID, UP_GRID, X_GRID
    scan = pd.read_parquet(ART / "scan_v4_entry_corrected.parquet")
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    ts = d["timestamp"]
    surv = scan[scan.reject_bonf_05 & (scan.n_events >= 30) & (scan.p_conditional >= 0.75)].copy()
    surv["uplift"] = surv.p_conditional - surv.p_baseline
    # Take top 40 by composite: high p_cond + high uplift + adequate sample
    surv["score"] = -np.log10(surv.p_value_bonferroni.clip(1e-300)) + 5*surv.uplift + np.log1p(surv.n_events)*0.3
    cand = surv.sort_values("score", ascending=False).head(40)
    print(f"validating top {len(cand)} entry-to-max candidates (from {len(surv)} surv with p_cond>=0.75)")
    val = run_validation(cand, close, ts, scan, list(N_GRID), list(PP_GRID), list(UP_GRID), list(X_GRID))
    val["N_days"] = val["N"]//6
    xmap = {1:'next 4h', 2:'next 8h', 3:'next 12h', 6:'next 1d', 12:'next 2d', 24:'next 4d', 48:'next 8d', 96:'next 16d', 168:'next 28d'}
    val["X_lbl"] = val["X"].map(xmap)
    val.to_parquet(ART / "validation_v4.parquet")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format","{:.4g}".format)
    cols = ["N_days","PP","UP","X_lbl","n_events_FULL","p_cond_FULL","p_baseline_FULL","uplift_FULL",
            "ci_lo","ci_hi","OOS_n","OOS_p_cond","R1_p_cond","R2_p_cond","R3_p_cond","regime_pass_all",
            "nb_positive","nb_total","robust"]
    print("\n=== ALL ENTRY-TO-MAX CANDIDATES (sorted by p_cond) ===")
    print(val[cols].sort_values("p_cond_FULL", ascending=False).to_string(index=False))
    print(f"\nrobust: {int(val.robust.sum())} of {len(val)}")
    if val.robust.sum():
        print("\n=== ROBUST ENTRY-TO-MAX WINNERS ===")
        print(val[val.robust][cols].sort_values("uplift_FULL", ascending=False).to_string(index=False))
