"""Validate 4h survivors: bootstrap CI, OOS test, regime split, neighborhood stability.

Strategy: too many survivors (575) to validate each individually. We
1) Cluster survivors via neighborhood and pick representative top cells.
2) Validate the top picks with the full OOS + regime + bootstrap gauntlet.
3) Report robust resistance lines (those that survive all gates).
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


def bootstrap_ci(succ: np.ndarray, n_iter: int = 1000, block_mean: float = 12.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(succ)
    boot = np.empty(n_iter)
    for b in range(n_iter):
        idx = stationary_bootstrap_indices(n, block_mean, rng)
        boot[b] = succ[idx].mean()
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def trough_to_max_baseline(close_window, X, UP):
    T = len(close_window)
    if T <= X:
        return float("nan")
    hits = 0; tot = 0
    for t in range(T - X):
        win = close_window[t:t + X + 1]
        ti = int(np.argmin(win))
        b = win[ti:].max() / win[ti] - 1
        if b >= UP / 100.0:
            hits += 1
        tot += 1
    return hits / tot if tot else float("nan")


def eval_cell_on_window(close_window: np.ndarray, N: int, PP: float, UP: float, X: int, baseline: float):
    from precompute_4h import build_sp_matrix
    from events_4h import detect_drop_events
    from scan_4h import event_bounce_matrix_vec
    sp_row = build_sp_matrix(close_window, [N])[0]
    events = detect_drop_events(close_window, sp_row, PP)
    if len(events) == 0:
        return dict(n_events=0, n_success=0, p_conditional=float("nan"), p_value=1.0, p_baseline=baseline,
                     succ_array=np.array([], dtype=int))
    bm = event_bounce_matrix_vec(close_window, events, X)
    col = bm[:, X - 1]
    valid = ~np.isnan(col)
    n = int(valid.sum())
    if n == 0:
        return dict(n_events=0, n_success=0, p_conditional=float("nan"), p_value=1.0, p_baseline=baseline,
                     succ_array=np.array([], dtype=int))
    succ = (col[valid] >= UP / 100.0).astype(int)
    k = int(succ.sum())
    pv = float(1.0 - binom.cdf(k - 1, n, baseline))
    pv = max(0.0, min(1.0, pv))
    return dict(n_events=n, n_success=k, p_conditional=k / n, p_value=pv, p_baseline=baseline, succ_array=succ)


def neighborhood_stability_count(scan_df: pd.DataFrame, cell: dict, N_grid, PP_grid, UP_grid, X_grid) -> dict:
    """E10: 8-step strict neighborhood (one step on each of two adjacent axes). Count positive-uplift."""
    Ni = N_grid.index(cell["N"]); PPi = PP_grid.index(cell["PP"])
    UPi = UP_grid.index(cell["UP"]); Xi = X_grid.index(cell["X"])
    from itertools import combinations
    coords = [Ni, PPi, UPi, Xi]
    grids = [N_grid, PP_grid, UP_grid, X_grid]
    positive = 0; total = 0; details = []
    for a, b in combinations(range(4), 2):
        for da in [-1, 1]:
            for db in [-1, 1]:
                cc = list(coords)
                cc[a] += da; cc[b] += db
                if not all(0 <= cc[i] < len(grids[i]) for i in range(4)):
                    continue
                nN, nPP, nUP, nX = (grids[i][cc[i]] for i in range(4))
                row = scan_df[(scan_df.N == nN) & (scan_df.PP == nPP) & (scan_df.UP == nUP) & (scan_df.X == nX)]
                if not len(row):
                    continue
                r = row.iloc[0]
                uplift = float(r.p_conditional - r.p_baseline)
                total += 1
                if uplift >= 0.05 and r.n_events >= 10:
                    positive += 1
                details.append((nN, nPP, nUP, nX, int(r.n_events), float(r.p_conditional), uplift))
    return {"positive": positive, "total": total, "details": details}


def pick_top_candidates(scan_df: pd.DataFrame, k_top: int = 30) -> pd.DataFrame:
    """Pick top candidates by a composite score: low Bonf p AND high uplift, with sample-size guard."""
    s = scan_df[(scan_df.reject_bonf_05) & (scan_df.n_events >= 30) & (scan_df.p_conditional >= 0.80)].copy()
    s["uplift"] = s["p_conditional"] - s["p_baseline"]
    # Composite: rank by -log10(bonf p) + 10 * uplift, with sample size as tiebreaker
    s["score"] = -np.log10(s["p_value_bonferroni"].clip(1e-300)) + 5 * s["uplift"] + np.log1p(s["n_events"]) * 0.5
    s = s.sort_values("score", ascending=False)
    # Also force-include top-10 by uplift to ensure high-effect cells get tested
    top_uplift = scan_df[(scan_df.reject_bonf_05) & (scan_df.n_events >= 30) & (scan_df.p_conditional >= 0.80)] \
        .assign(uplift=lambda d: d.p_conditional - d.p_baseline) \
        .sort_values("uplift", ascending=False).head(15)
    top_pv = scan_df[(scan_df.reject_bonf_05) & (scan_df.n_events >= 30) & (scan_df.p_conditional >= 0.80)] \
        .sort_values("p_value_bonferroni").head(15)
    combined = pd.concat([s.head(k_top), top_uplift, top_pv]).drop_duplicates(["N","PP","UP","X"]).head(k_top + 10)
    return combined


def run_validation(candidates: pd.DataFrame, close: np.ndarray, timestamps: np.ndarray, scan_df: pd.DataFrame,
                    grids=None):
    if grids is None:
        from grid_4h import N_GRID, PP_GRID, UP_GRID, X_GRID
    else:
        N_GRID, PP_GRID, UP_GRID, X_GRID = grids
    ts = pd.to_datetime(timestamps)
    # IS = first 80%, OOS = last 20%
    cutoff = int(len(close) * 0.80)
    is_close = close[:cutoff]; oos_close = close[cutoff:]
    is_ts_end = ts[cutoff - 1]; oos_ts_start = ts[cutoff]
    # Regime subperiods
    mask_a = ts < pd.Timestamp("2020-01-01")
    mask_b = (ts >= pd.Timestamp("2020-01-01")) & (ts < pd.Timestamp("2021-11-01"))
    mask_c = ts >= pd.Timestamp("2021-11-01")
    regimes = {"R1_2017-2019": close[mask_a], "R2_2020_2021Q3": close[mask_b], "R3_2021Q4_present": close[mask_c]}
    out = []
    for _, c in candidates.iterrows():
        N, PP, UP, X = int(c.N), float(c.PP), float(c.UP), int(c.X)
        row = {"N": N, "PP": PP, "UP": UP, "X": X,
               "n_events_FULL": int(c.n_events), "p_cond_FULL": float(c.p_conditional),
               "p_baseline_FULL": float(c.p_baseline),
               "uplift_FULL": float(c.p_conditional - c.p_baseline),
               "p_value_bonferroni": float(c.p_value_bonferroni)}
        # Bootstrap CI on full sample
        full_res = eval_cell_on_window(close, N, PP, UP, X, float(c.p_baseline))
        succ = full_res["succ_array"]
        if len(succ):
            lo, hi = bootstrap_ci(succ, n_iter=1000, block_mean=12.0, seed=42)
            row["ci_lo"], row["ci_hi"] = lo, hi
        else:
            row["ci_lo"], row["ci_hi"] = float("nan"), float("nan")
        # In-sample
        base_is = trough_to_max_baseline(is_close, X, UP)
        is_r = eval_cell_on_window(is_close, N, PP, UP, X, base_is)
        row.update({"IS_n": is_r["n_events"], "IS_p_cond": is_r["p_conditional"],
                    "IS_baseline": base_is, "IS_p_value": is_r["p_value"]})
        # OOS
        base_oos = trough_to_max_baseline(oos_close, X, UP)
        oos_r = eval_cell_on_window(oos_close, N, PP, UP, X, base_oos)
        row.update({"OOS_n": oos_r["n_events"], "OOS_p_cond": oos_r["p_conditional"],
                    "OOS_baseline": base_oos, "OOS_p_value": oos_r["p_value"],
                    "OOS_uplift": (oos_r["p_conditional"] - base_oos) if not np.isnan(oos_r["p_conditional"]) else float("nan"),
                    "OOS_in_FULL_CI": bool(row["ci_lo"] <= oos_r["p_conditional"] <= row["ci_hi"]) if not np.isnan(oos_r["p_conditional"]) else False})
        # Regimes
        regime_ok = True
        for rn, cw in regimes.items():
            br = trough_to_max_baseline(cw, X, UP)
            rr = eval_cell_on_window(cw, N, PP, UP, X, br)
            row[f"{rn}_n"] = rr["n_events"]
            row[f"{rn}_p_cond"] = rr["p_conditional"]
            row[f"{rn}_baseline"] = br
            row[f"{rn}_uplift"] = (rr["p_conditional"] - br) if not np.isnan(rr["p_conditional"]) else float("nan")
            row[f"{rn}_p_value"] = rr["p_value"]
            row[f"{rn}_reject_05"] = bool(rr["p_value"] < 0.05) and rr["n_events"] >= 5
            if not row[f"{rn}_reject_05"]:
                regime_ok = False
        row["regime_pass_all"] = regime_ok
        # Neighborhood
        nb = neighborhood_stability_count(scan_df, {"N": N, "PP": PP, "UP": UP, "X": X}, N_GRID, PP_GRID, UP_GRID, X_GRID)
        row["nb_positive"] = nb["positive"]; row["nb_total"] = nb["total"]
        row["nb_pass"] = nb["positive"] >= max(1, nb["total"] // 2)
        # Overall robustness
        row["robust"] = (row["OOS_in_FULL_CI"] and row["regime_pass_all"] and row["nb_pass"]
                         and not np.isnan(row["OOS_p_cond"]) and row["OOS_p_cond"] >= 0.70
                         and row["OOS_n"] >= 5)
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    scan = pd.read_parquet(ART / "scan_4h_corrected.parquet")
    d = np.load(ART / "precompute_4h.npz", allow_pickle=True)
    close = d["close"].astype(float)
    ts = d["timestamp"]
    print(f"data span: {ts[0]} .. {ts[-1]}  ({len(close)} bars)")
    print(f"survivors before validation: {(scan.reject_bonf_05 & (scan.n_events>=30) & (scan.p_conditional>=0.80)).sum()}")
    cand = pick_top_candidates(scan, k_top=30)
    print(f"validating top {len(cand)} representative candidates...")
    val = run_validation(cand, close, ts, scan)
    val.to_parquet(ART / "validation_4h.parquet")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); pd.set_option("display.float_format", "{:.4g}".format)
    cols = ["N","PP","UP","X","n_events_FULL","p_cond_FULL","p_baseline_FULL","uplift_FULL",
            "ci_lo","ci_hi","OOS_n","OOS_p_cond","OOS_uplift","OOS_in_FULL_CI",
            "R1_2017-2019_p_cond","R2_2020_2021Q3_p_cond","R3_2021Q4_present_p_cond","regime_pass_all",
            "nb_positive","nb_total","robust"]
    print(val[cols].to_string(index=False))
    print(f"\nrobust survivors: {int(val['robust'].sum())} of {len(val)}")
