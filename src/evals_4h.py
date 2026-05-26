"""Sanity evals E1-E5 for the 4h pipeline. Plus E10 cluster check."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def E1_baseline_independent(close, UP=5.0, X=12):
    from precompute_4h import build_recovery_tensor, build_baseline_cdf, build_baseline_trough_to_max
    max_rec, _ = build_recovery_tensor(close, X)
    fast_unc = build_baseline_cdf(close, [X], [UP], max_rec)[0, 0]
    fast_t2m = build_baseline_trough_to_max(close, [X], [UP])[0, 0]
    # brute for unc
    T = len(close)
    unc_hits = 0; t2m_hits = 0; tot = 0
    for t in range(T - X):
        win = close[t:t+X+1]
        # unc: max forward from t+1
        if win[1:].max() / win[0] - 1 >= UP / 100.0:
            unc_hits += 1
        # t2m: trough-to-max within window
        ti = int(np.argmin(win))
        m = win[ti:].max()
        if m / win[ti] - 1 >= UP / 100.0:
            t2m_hits += 1
        tot += 1
    slow_unc = unc_hits / tot
    slow_t2m = t2m_hits / tot
    ok = abs(fast_unc - slow_unc) < 1e-12 and abs(fast_t2m - slow_t2m) < 1e-12
    return ok, {"fast_unc": fast_unc, "slow_unc": slow_unc,
                "fast_t2m": fast_t2m, "slow_t2m": slow_t2m,
                "diff_unc": fast_unc - slow_unc, "diff_t2m": fast_t2m - slow_t2m}


def E2_recovery_tensor_random(close, n_samples=50, X_max=168, seed=0):
    from precompute_4h import build_recovery_tensor
    max_rec, min_tro = build_recovery_tensor(close, X_max)
    rng = np.random.default_rng(seed)
    T = len(close)
    errs = []
    for _ in range(n_samples):
        t = int(rng.integers(0, T - X_max - 1))
        k = int(rng.integers(0, X_max))
        h = k + 1
        brute_max = close[t+1:t+h+1].max() / close[t]
        brute_min = close[t+1:t+h+1].min() / close[t]
        if abs(max_rec[t, k] - brute_max) > 1e-12 or abs(min_tro[t, k] - brute_min) > 1e-12:
            errs.append((t, k))
    return len(errs) == 0, {"n_samples": n_samples, "n_errors": len(errs)}


def E3_drop_events_inspect(close, sp, timestamps, N_idx=2, N_value=24, PP=11.0, n_show=5):
    from events_4h import detect_drop_events
    sp_row = sp[N_idx]
    events = detect_drop_events(close, sp_row, PP)
    rows = []
    for e in events[:n_show]:
        rows.append({
            "timestamp": str(timestamps[e]),
            "close": float(close[e]),
            "sp": float(sp_row[e]),
            "ratio": float(close[e] / sp_row[e]),
            "expected_max": float(1 - PP / 100),
        })
    ok = all(r["ratio"] <= r["expected_max"] + 1e-12 for r in rows) and len(events) > 0
    return ok, {"first_events": rows, "n_total": int(len(events))}


def E4_softest_hypothesis(scan_df):
    # Use PP=1.0, UP=0.5, X=168 (softest in our grid)
    cells = scan_df[(scan_df.PP == 1.0) & (scan_df.UP == 0.5) & (scan_df.X == 168)]
    if not len(cells):
        return False, {"error": "missing"}
    row = cells.iloc[cells["N"].argmax()].to_dict()
    diff = row["p_conditional"] - row["p_baseline"]
    return abs(diff) <= 0.10, {"cell": {k: row[k] for k in ["N","PP","UP","X","n_events","p_conditional","p_baseline"]},
                                "diff": float(diff)}


def E5_strictest_hypothesis(scan_df):
    # PP=19, UP=15, X=1 — very few events expected
    cells = scan_df[(scan_df.PP == 19.0) & (scan_df.UP == 15.0) & (scan_df.X == 1)]
    if not len(cells):
        return False, {"error": "missing"}
    max_n = int(cells["n_events"].max())
    # Spec threshold: >20 events would indicate event-detector leak.
    return max_n <= 20, {"max_n": max_n, "spec_threshold": 20,
                         "cells": cells[["N","PP","UP","X","n_events"]].to_dict(orient="records")}


def run_all():
    d = np.load(ART / "precompute_4h.npz", allow_pickle=True)
    close = d["close"].astype(float)
    sp = d["sp"]
    timestamps = d["timestamp"]
    scan = pd.read_parquet(ART / "scan_4h_corrected.parquet")
    out = {}
    for name, fn in [
        ("E1_baseline_independent", lambda: E1_baseline_independent(close, 5.0, 12)),
        ("E2_recovery_tensor_random", lambda: E2_recovery_tensor_random(close)),
        ("E3_drop_events_inspect", lambda: E3_drop_events_inspect(close, sp, timestamps)),
        ("E4_softest_hypothesis", lambda: E4_softest_hypothesis(scan)),
        ("E5_strictest_hypothesis", lambda: E5_strictest_hypothesis(scan)),
    ]:
        try:
            ok, detail = fn()
            out[name] = {"pass": bool(ok), "detail": detail}
        except Exception as e:
            out[name] = {"pass": False, "error": f"{type(e).__name__}: {e}"}
    return out


if __name__ == "__main__":
    import json
    r = run_all()
    for k, v in r.items():
        status = "PASS" if v.get("pass") else "FAIL"
        print(f"{k}: {status}")
        if "detail" in v:
            d = v["detail"]
            if isinstance(d, dict):
                short = {kk: vv for kk, vv in list(d.items())[:5]}
                print(f"  detail: {short}")
        else:
            print(f"  error: {v.get('error')}")
    (ART / "evals_4h.json").write_text(json.dumps(r, indent=2, default=str))
