"""E1-E5 sanity checks. Each returns (pass: bool, detail: dict)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def E1_baseline_independent(close: np.ndarray, UP: float = 5.0, X: int = 7):
    """Brute force compute baseline; compare to vectorized."""
    from precompute import build_recovery_tensor, build_baseline_cdf
    max_rec, _ = build_recovery_tensor(close, X)
    fast = build_baseline_cdf(close, [X], [UP], max_rec)[0, 0]
    # brute
    T = len(close)
    hits = 0; total = 0
    for t in range(T - X):
        m = close[t + 1: t + X + 1].max()
        if m / close[t] - 1 >= UP / 100.0:
            hits += 1
        total += 1
    slow = hits / total
    ok = abs(fast - slow) < 1e-12
    return ok, {"fast": float(fast), "slow": float(slow), "diff": float(fast - slow)}


def E2_recovery_tensor_random(close: np.ndarray, n_samples: int = 50, X_max: int = 21, seed: int = 0):
    from precompute import build_recovery_tensor
    max_rec, min_tro = build_recovery_tensor(close, X_max)
    rng = np.random.default_rng(seed)
    T = len(close)
    errs = []
    for _ in range(n_samples):
        t = int(rng.integers(0, T - X_max - 1))
        k = int(rng.integers(0, X_max))
        horizon = k + 1
        brute_max = close[t + 1: t + horizon + 1].max() / close[t]
        brute_min = close[t + 1: t + horizon + 1].min() / close[t]
        e1 = abs(max_rec[t, k] - brute_max)
        e2 = abs(min_tro[t, k] - brute_min)
        if e1 > 1e-12 or e2 > 1e-12:
            errs.append((t, k, e1, e2))
    return len(errs) == 0, {"n_samples": n_samples, "n_errors": len(errs), "first_errors": errs[:5]}


def E3_drop_events_inspect(close, sp, dates, N: int = 30, PP: float = 10.0, n_show: int = 5):
    from events import detect_drop_events
    from precompute import build_sp_matrix
    N_grid = [N]
    sp_row = build_sp_matrix(close, N_grid)[0]
    events = detect_drop_events(close, sp_row, PP)
    rows = []
    for e in events[:n_show]:
        rows.append({
            "date": str(dates[e]),
            "close": float(close[e]),
            "sp": float(sp_row[e]),
            "ratio": float(close[e] / sp_row[e]),
            "expected_max": float(1 - PP / 100),
        })
    ok = all(r["ratio"] <= r["expected_max"] + 1e-12 for r in rows) and len(events) > 0
    return ok, {"first_events": rows, "n_total": int(len(events))}


def E4_softest_hypothesis(scan_df: pd.DataFrame):
    """PP=2, UP=2, X=21 — should be near baseline. But our UP grid is [3,5,10], so use UP=3."""
    # closest to softest available
    candidates = scan_df[(scan_df["PP"] == 2.0) & (scan_df["UP"] == 3.0) & (scan_df["X"] == 21)]
    if len(candidates) == 0:
        return False, {"error": "no PP=2 UP=3 X=21 cell"}
    row = candidates.iloc[candidates["N"].argmax()].to_dict()
    diff = row["p_conditional"] - row["p_baseline"]
    ok = abs(diff) <= 0.20  # softest will still differ; just sanity bound
    return ok, {"cell": row, "diff": float(diff)}


def E5_strictest_hypothesis(scan_df: pd.DataFrame):
    """PP=18, UP=10, X=1 — should have very few events."""
    # closest: PP=18, UP=10, X=1
    candidates = scan_df[(scan_df["PP"] == 18.0) & (scan_df["UP"] == 10.0) & (scan_df["X"] == 1)]
    if len(candidates) == 0:
        return False, {"error": "no such cell"}
    max_n = int(candidates["n_events"].max())
    ok = max_n <= 20
    return ok, {"max_n_events": max_n, "rows": candidates[["N","PP","UP","X","n_events","p_conditional"]].to_dict(orient="records")}


def run_all_evals():
    d = np.load(ART / "precompute.npz", allow_pickle=True)
    close = d["close"].astype(float)
    sp = d["sp"]
    dates = d["dates"]
    scan = pd.read_parquet(ART / "scan_results_corrected.parquet")
    results = {}
    for name, fn in [
        ("E1_baseline_independent", lambda: E1_baseline_independent(close, 5.0, 7)),
        ("E2_recovery_tensor_random", lambda: E2_recovery_tensor_random(close, 50, 21)),
        ("E3_drop_events_inspect", lambda: E3_drop_events_inspect(close, sp, dates, 30, 10.0, 5)),
        ("E4_softest_hypothesis", lambda: E4_softest_hypothesis(scan)),
        ("E5_strictest_hypothesis", lambda: E5_strictest_hypothesis(scan)),
    ]:
        try:
            ok, detail = fn()
            results[name] = {"pass": bool(ok), "detail": detail}
        except Exception as e:
            results[name] = {"pass": False, "error": f"{type(e).__name__}: {e}"}
    return results


if __name__ == "__main__":
    import json
    r = run_all_evals()
    for k, v in r.items():
        print(f"{k}: pass={v.get('pass')}")
        if not v.get("pass"):
            print(f"  detail: {v.get('detail', v.get('error'))}")
        else:
            d = v.get("detail")
            if isinstance(d, dict):
                preview = {kk: vv for kk, vv in list(d.items())[:3]}
                print(f"  preview: {preview}")
    (ART / "evals.json").write_text(json.dumps(r, indent=2, default=str))
