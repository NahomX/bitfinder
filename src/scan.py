"""Grid scan: for each (N, PP, UP, X) compute conditional bounce probability and p-value.

Bounce definition (G6): for a drop event at bar t with window X,
  trough_idx = argmin(close[t : t+X+1])    # trough may be t itself
  bounce_pct = max(close[trough_idx : t+X+1]) / close[trough_idx] - 1
  bounce_success = bounce_pct >= UP/100
Null: P(bounce_success | drop) = baseline_unconditional(UP, X).
One-sided binomial test p-value: P(K >= k | n, p_baseline).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binomtest

ART = Path(__file__).resolve().parent.parent / "artifacts"


def event_bounce_success(close: np.ndarray, t: int, X: int, UP_pct: float) -> tuple[bool, float, int]:
    """Return (success, bounce_pct, trough_idx) for an event at t with window X."""
    end = min(t + X + 1, len(close))
    window = close[t:end]
    trough_local = int(np.argmin(window))
    trough_close = window[trough_local]
    rest = close[t + trough_local : end]
    max_after = rest.max()
    bounce_pct = max_after / trough_close - 1.0
    return bool(bounce_pct >= UP_pct / 100.0), float(bounce_pct), t + trough_local


def event_bounce_matrix(close: np.ndarray, events: np.ndarray, X_max: int) -> np.ndarray:
    """For each event index e and each horizon k (1..X_max), compute the best bounce
    achievable in the window close[e : e+k+1] using trough-to-max rule.
    Returns shape (n_events, X_max) of bounce percentages (or NaN where window truncated)."""
    T = len(close)
    out = np.full((len(events), X_max), np.nan)
    for i, e in enumerate(events):
        end_max = min(e + X_max + 1, T)
        window = close[e:end_max]
        for k in range(X_max):
            horizon = k + 1
            if e + horizon >= T:
                break
            wlen = horizon + 1
            sub = window[:wlen]
            # trough is min of close[e : e+horizon+1] inclusive
            trough_local = int(np.argmin(sub))
            trough_close = sub[trough_local]
            max_after = sub[trough_local:].max()
            out[i, k] = max_after / trough_close - 1.0
    return out


def run_grid(close, sp, events_dict, N_grid, PP_grid, UP_grid, X_grid, baseline) -> pd.DataFrame:
    X_max = max(X_grid)
    rows = []
    # cache per-(N,PP) bounce matrices
    for ni, N in enumerate(N_grid):
        for PP in PP_grid:
            events = events_dict[(int(N), float(PP))]
            if len(events) == 0:
                for X in X_grid:
                    for UP in UP_grid:
                        rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, p_conditional=float("nan"),
                                         p_baseline=float(baseline[X_grid.index(X), UP_grid.index(UP)]),
                                         p_value_raw=1.0, n_success=0,
                                         mean_bounce_pct=float("nan"),
                                         median_bounce_pct=float("nan")))
                continue
            bm = event_bounce_matrix(close, events, X_max)  # (n_events, X_max)
            for X in X_grid:
                k = X - 1
                col = bm[:, k]
                valid = ~np.isnan(col)
                n = int(valid.sum())
                for UP in UP_grid:
                    p_base = float(baseline[X_grid.index(X), UP_grid.index(UP)])
                    if n == 0:
                        rows.append(dict(N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, p_conditional=float("nan"),
                                         p_baseline=p_base, p_value_raw=1.0, n_success=0,
                                         mean_bounce_pct=float("nan"),
                                         median_bounce_pct=float("nan")))
                        continue
                    succ = col[valid] >= UP / 100.0
                    k_succ = int(succ.sum())
                    p_cond = k_succ / n
                    try:
                        pv = binomtest(k_succ, n, p_base, alternative="greater").pvalue
                    except Exception:
                        pv = 1.0
                    rows.append(dict(
                        N=int(N), PP=float(PP), UP=float(UP), X=int(X),
                        n_events=n, p_conditional=float(p_cond),
                        p_baseline=p_base, p_value_raw=float(pv),
                        n_success=k_succ,
                        mean_bounce_pct=float(col[valid].mean()),
                        median_bounce_pct=float(np.median(col[valid])),
                    ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from events import detect_all_events
    d = np.load(ART / "precompute.npz", allow_pickle=True)
    close = d["close"]; sp = d["sp"]
    N_grid = [int(x) for x in d["N_grid"]]
    PP_grid = [float(x) for x in d["PP_grid"]]
    UP_grid = [float(x) for x in d["UP_grid"]]
    X_grid = [int(x) for x in d["X_grid"]]
    baseline = d["baseline"]
    events_dict = detect_all_events(close, sp, N_grid, PP_grid)
    df = run_grid(close, sp, events_dict, N_grid, PP_grid, UP_grid, X_grid, baseline)
    df.to_parquet(ART / "scan_results.parquet")
    print(f"grid cells: {len(df)}")
    print(f"cells with n_events>=30: {(df['n_events']>=30).sum()}")
    print(f"cells with p_conditional >= 0.80: {(df['p_conditional']>=0.80).sum()}")
    print("\nTop 15 by p_conditional (n>=30):")
    top = df[df["n_events"] >= 30].sort_values("p_conditional", ascending=False).head(15)
    print(top[["N","PP","UP","X","n_events","p_conditional","p_baseline","p_value_raw"]].to_string(index=False))
