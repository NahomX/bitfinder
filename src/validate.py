"""Out-of-sample test, regime split, block bootstrap CI for surviving candidates."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binomtest

ART = Path(__file__).resolve().parent.parent / "artifacts"


def _eval_cell_on_window(close_window: np.ndarray, N: int, PP: float, UP: float, X: int, baseline_unc: float):
    from precompute import build_sp_matrix
    from events import detect_drop_events
    from scan import event_bounce_matrix
    sp_row = build_sp_matrix(close_window, [N])[0]
    events = detect_drop_events(close_window, sp_row, PP)
    if len(events) == 0:
        return dict(n_events=0, n_success=0, p_conditional=float("nan"), p_value=1.0, p_baseline=baseline_unc)
    bm = event_bounce_matrix(close_window, events, X)
    col = bm[:, X - 1]
    valid = ~np.isnan(col)
    n = int(valid.sum())
    if n == 0:
        return dict(n_events=0, n_success=0, p_conditional=float("nan"), p_value=1.0, p_baseline=baseline_unc)
    succ = (col[valid] >= UP / 100.0).astype(int)
    k = int(succ.sum())
    try:
        pv = binomtest(k, n, baseline_unc, alternative="greater").pvalue
    except Exception:
        pv = 1.0
    return dict(n_events=n, n_success=k, p_conditional=k / n, p_value=float(pv), p_baseline=baseline_unc)


def _baseline_on_window(close_window: np.ndarray, UP: float, X: int) -> float:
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


def bootstrap_ci(succ: np.ndarray, n_iter: int = 1000, block_mean: float = 10.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(succ)
    boot = np.empty(n_iter)
    for b in range(n_iter):
        idx = stationary_bootstrap_indices(n, block_mean, rng)
        boot[b] = succ[idx].mean()
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def get_event_success_array(close_window: np.ndarray, N: int, PP: float, UP: float, X: int) -> np.ndarray:
    from precompute import build_sp_matrix
    from events import detect_drop_events
    from scan import event_bounce_matrix
    sp_row = build_sp_matrix(close_window, [N])[0]
    events = detect_drop_events(close_window, sp_row, PP)
    if len(events) == 0:
        return np.array([], dtype=int)
    bm = event_bounce_matrix(close_window, events, X)
    col = bm[:, X - 1]
    valid = ~np.isnan(col)
    return (col[valid] >= UP / 100.0).astype(int)


def run_validation(candidates: pd.DataFrame, close: np.ndarray, dates: np.ndarray):
    n = len(close)
    # in-sample = first 80%, OOS = last 20%
    cutoff = int(n * 0.80)
    is_close = close[:cutoff]; is_dates = dates[:cutoff]
    oos_close = close[cutoff:]; oos_dates = dates[cutoff:]
    # regime subperiods (calendar dates)
    dates_pd = pd.to_datetime(dates)
    mask_a = dates_pd < pd.Timestamp("2020-01-01")
    mask_b = (dates_pd >= pd.Timestamp("2020-01-01")) & (dates_pd < pd.Timestamp("2021-11-01"))
    mask_c = dates_pd >= pd.Timestamp("2021-11-01")
    regimes = {
        "2017-2019": close[mask_a],
        "2020_2021Q3": close[mask_b],
        "2021Q4_present": close[mask_c],
    }
    out = []
    for _, c in candidates.iterrows():
        row = {k: c[k] for k in ["N", "PP", "UP", "X", "n_events", "p_conditional", "p_baseline", "p_value_raw", "p_value_bonferroni"]}
        # Bootstrap CI on full-sample event series
        succ = get_event_success_array(close, int(c.N), float(c.PP), float(c.UP), int(c.X))
        if len(succ):
            lo, hi = bootstrap_ci(succ, n_iter=1000, block_mean=10.0, seed=42)
            row["ci_lo"] = lo
            row["ci_hi"] = hi
        else:
            row["ci_lo"] = float("nan"); row["ci_hi"] = float("nan")

        # In-sample only re-eval
        base_is = _baseline_on_window(is_close, float(c.UP), int(c.X))
        is_res = _eval_cell_on_window(is_close, int(c.N), float(c.PP), float(c.UP), int(c.X), base_is)
        row["IS_n"] = is_res["n_events"]
        row["IS_p_cond"] = is_res["p_conditional"]
        row["IS_p_baseline"] = base_is
        row["IS_p_value"] = is_res["p_value"]

        # OOS eval
        base_oos = _baseline_on_window(oos_close, float(c.UP), int(c.X))
        oos_res = _eval_cell_on_window(oos_close, int(c.N), float(c.PP), float(c.UP), int(c.X), base_oos)
        row["OOS_n"] = oos_res["n_events"]
        row["OOS_p_cond"] = oos_res["p_conditional"]
        row["OOS_p_baseline"] = base_oos
        row["OOS_p_value"] = oos_res["p_value"]
        row["OOS_in_IS_CI"] = (
            bool(row["ci_lo"] <= oos_res["p_conditional"] <= row["ci_hi"])
            if not np.isnan(oos_res["p_conditional"]) else False
        )

        # Regime split
        for name, cw in regimes.items():
            base_r = _baseline_on_window(cw, float(c.UP), int(c.X))
            r = _eval_cell_on_window(cw, int(c.N), float(c.PP), float(c.UP), int(c.X), base_r)
            row[f"REG_{name}_n"] = r["n_events"]
            row[f"REG_{name}_p_cond"] = r["p_conditional"]
            row[f"REG_{name}_baseline"] = base_r
            row[f"REG_{name}_p_value"] = r["p_value"]
            row[f"REG_{name}_reject_05"] = bool(r["p_value"] < 0.05)
        # Overall regime pass: all three reject at uncorrected 0.05
        row["regime_pass_all"] = all(row[f"REG_{n}_reject_05"] for n in regimes.keys())
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    scan = pd.read_parquet(ART / "scan_results_corrected.parquet")
    survivors = scan[scan["reject_bonf_05"] & (scan["n_events"] >= 30) & (scan["p_conditional"] >= 0.80)]
    print(f"validating {len(survivors)} survivors...")
    d = np.load(ART / "precompute.npz", allow_pickle=True)
    close = d["close"].astype(float)
    dates = d["dates"]
    val = run_validation(survivors, close, dates)
    val.to_parquet(ART / "validation.parquet")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    cols = ["N","PP","UP","X","n_events","p_conditional","ci_lo","ci_hi",
            "IS_n","IS_p_cond","OOS_n","OOS_p_cond","OOS_in_IS_CI",
            "REG_2017-2019_p_cond","REG_2020_2021Q3_p_cond","REG_2021Q4_present_p_cond",
            "regime_pass_all"]
    print(val[cols].to_string(index=False))
