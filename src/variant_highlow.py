"""Variant 4 (v7_highlow): intraday HIGH/LOW (wick-inclusive) bounce-resistance scan.

Differs from the v4 close-to-close baseline in three explicit places:

  1. DROP TRIGGER (LOW-based, strict-reset state machine):
       event fires when  low(t) <= SP(t) * (1 - PP/100)
     instead of the close. SP(t) is the strictly-trailing N-day SMA of 4h CLOSES
     (anchor definition unchanged from v4). A wick that pierces the level counts
     even if the bar closes back above. Reset arm condition is unchanged and
     stays CLOSE-based: re-arm when close(t) >= SP(t). (Using close for the reset
     is conservative -- a low-based reset would re-arm more eagerly and inflate
     the event count; close-based reset is the honest "the bar genuinely closed
     back above the anchor" condition.)

  2. ENTRY PRICE: the threshold price  entry = SP(t) * (1 - PP/100).
     Rationale: with a low-based trigger the natural fill assumption is a resting
     limit order at the resistance level -- "you got filled at the level". The
     signal-bar low reached it, so the fill is realistic. This is also the
     cleaner, lower-variance choice than the signal-bar close.

  3. BOUNCE (entry-to-max HIGH): from entry, does max(high) over the next X bars
     reach >= entry * (1 + UP/100)? Highs of bars t+1 .. t+X (strictly forward).

Baseline is recomputed CONSISTENTLY for the matched comparison:
  unconditional P( max(high[s+1 : s+X+1]) / entry_s - 1 >= UP/100 )
where entry_s is the SAME entry definition applied at every bar. Because the
entry here depends on (N, PP) via SP, the unconditional baseline is computed
per (N, PP) cell over ALL bars where SP is defined -- i.e. "if you placed a
limit buy at SP*(1-PP/100) on every bar, how often would the next-X-bar high
clear +UP%?". This is the honest matched baseline: same entry, same bounce
metric, just unconditional on the drop event actually happening.

Significance: one-sided binomial (conditional successes vs matched baseline
rate), Bonferroni-corrected across the full grid.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUT = ART / "v7_highlow"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
from grid_v3 import N_GRID, PP_GRID, UP_GRID, X_GRID, GRID_SIZE, N_BARS_TO_DAYS, x_label


def build_sp_matrix(close: np.ndarray, N_grid) -> np.ndarray:
    """Strictly-trailing N-bar SMA of closes (anchor unchanged from v4)."""
    T = len(close)
    out = np.full((len(N_grid), T), np.nan)
    csum = np.concatenate([[0.0], np.cumsum(close, dtype=np.float64)])
    for i, N in enumerate(N_grid):
        if N >= T:
            continue
        idx = np.arange(N, T)
        out[i, idx] = (csum[idx] - csum[idx - N]) / N
    return out


def build_high_forward_max(high: np.ndarray, X_max: int) -> np.ndarray:
    """fwd_high_max[t, k] = max(high[t+1 : t+k+2]); the max HIGH over the next k+1 bars."""
    T = len(high)
    out = np.full((T, X_max), np.nan)
    for k in range(X_max):
        horizon = k + 1
        end = T - horizon
        if end <= 0:
            continue
        sw = sliding_window_view(high[1:], window_shape=horizon)  # rows start at t+1
        out[:end, k] = sw[:end].max(axis=1)
    return out


def detect_drop_events_low(low: np.ndarray, close: np.ndarray, sp_row: np.ndarray, PP: float) -> np.ndarray:
    """LOW-based strict-reset drop detector. Trigger: low <= SP*(1-PP/100).
    Re-arm: close >= SP (close-based reset, conservative)."""
    T = len(low)
    thresh_mult = 1.0 - PP / 100.0
    events = []
    armed = True
    valid = ~np.isnan(sp_row)
    first_valid = int(np.argmax(valid)) if np.any(valid) else T
    for t in range(first_valid, T):
        sp_t = sp_row[t]
        if np.isnan(sp_t):
            continue
        if armed:
            if low[t] <= sp_t * thresh_mult:
                events.append(t)
                armed = False
        else:
            if close[t] >= sp_t:
                armed = True
    return np.array(events, dtype=np.int64)


def run_scan(close, high, low, sp, fwd_high_max, UP_arr, entry_mode):
    """entry_mode: 'threshold' -> entry = SP*(1-PP/100) (limit-fill-at-level)
                   'close'     -> entry = close[t]    (realistic signal-bar fill,
                                   directly comparable to the v4 close-to-close def)
    Returns a scan DataFrame. The matched unconditional baseline is recomputed
    consistently for whichever entry definition is in use."""
    rows = []
    T = len(close)
    t0 = time.time()
    for ni, N in enumerate(N_GRID):
        sp_row = sp[ni]
        for PP in PP_GRID:
            thresh_mult = 1.0 - PP / 100.0
            if entry_mode == "threshold":
                entry_all = sp_row * thresh_mult            # per-(N,PP) limit level
            else:  # close
                entry_all = np.where(~np.isnan(sp_row), close, np.nan)  # signal-bar close, gated to SP-defined bars

            # ---- matched unconditional baseline for this (N, PP) ----
            base_rate = np.zeros((len(X_GRID), len(UP_GRID)))
            for xi, X in enumerate(X_GRID):
                fcol = fwd_high_max[:, X - 1]
                ok = ~np.isnan(fcol) & ~np.isnan(entry_all) & (entry_all > 0)
                if ok.sum() == 0:
                    continue
                ratio = fcol[ok] / entry_all[ok] - 1.0      # max forward HIGH return from entry
                base_rate[xi] = (ratio[:, None] >= UP_arr[None, :]).mean(axis=0)

            events = detect_drop_events_low(low, close, sp_row, float(PP))
            n_ev_total = len(events)
            for xi, X in enumerate(X_GRID):
                fcol = fwd_high_max[:, X - 1]
                if n_ev_total == 0:
                    for ui, UP in enumerate(UP_GRID):
                        rows.append(dict(N=int(N), N_days=N_BARS_TO_DAYS.get(int(N), int(N)/6),
                                         PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0, p_conditional=np.nan,
                                         p_baseline=float(base_rate[xi, ui]),
                                         uplift=np.nan, p_value_raw=1.0,
                                         mean_bounce_pct=np.nan, median_bounce_pct=np.nan))
                    continue
                ev_entry = entry_all[events]
                ev_fhigh = fcol[events]
                valid = ~np.isnan(ev_fhigh) & ~np.isnan(ev_entry) & (ev_entry > 0)
                n = int(valid.sum())
                if n == 0:
                    for ui, UP in enumerate(UP_GRID):
                        rows.append(dict(N=int(N), N_days=N_BARS_TO_DAYS.get(int(N), int(N)/6),
                                         PP=float(PP), UP=float(UP), X=int(X),
                                         n_events=0, n_success=0, p_conditional=np.nan,
                                         p_baseline=float(base_rate[xi, ui]),
                                         uplift=np.nan, p_value_raw=1.0,
                                         mean_bounce_pct=np.nan, median_bounce_pct=np.nan))
                    continue
                bounce = ev_fhigh[valid] / ev_entry[valid] - 1.0
                succ = bounce[:, None] >= UP_arr[None, :]
                k_succ = succ.sum(axis=0)
                p_cond = k_succ / n
                p_base = base_rate[xi]
                p_vals = np.clip(1.0 - binom.cdf(k_succ - 1, n, p_base), 0.0, 1.0)
                mean_b = float(bounce.mean()) * 100
                median_b = float(np.median(bounce)) * 100
                for ui, UP in enumerate(UP_GRID):
                    rows.append(dict(N=int(N), N_days=N_BARS_TO_DAYS.get(int(N), int(N)/6),
                                     PP=float(PP), UP=float(UP), X=int(X),
                                     n_events=n, n_success=int(k_succ[ui]),
                                     p_conditional=float(p_cond[ui]),
                                     p_baseline=float(p_base[ui]),
                                     uplift=float(p_cond[ui] - p_base[ui]),
                                     p_value_raw=float(p_vals[ui]),
                                     mean_bounce_pct=mean_b, median_bounce_pct=median_b))
        if (ni + 1) % 12 == 0 or ni == len(N_GRID) - 1:
            print(f"  [{entry_mode}] scanned N {ni+1}/{len(N_GRID)}, elapsed {time.time()-t0:.1f}s")
    return pd.DataFrame(rows)


def finalize(scan, label):
    """Bonferroni over the full grid, write artifacts, return survivors."""
    M = len(scan)
    pv = scan["p_value_raw"].fillna(1.0).to_numpy()
    scan["p_value_bonferroni"] = np.minimum(pv * M, 1.0)
    scan["reject_bonf_05"] = scan["p_value_bonferroni"] <= 0.05
    scan["x_label"] = scan["X"].map(lambda x: x_label(int(x)))
    scan.to_parquet(OUT / f"scan_v7_highlow_{label}.parquet")
    surv = scan[(scan["reject_bonf_05"]) & (scan["n_events"] >= 30)].copy().sort_values("p_value_bonferroni")
    cols = ["N", "N_days", "PP", "UP", "X", "x_label", "n_events", "n_success",
            "p_conditional", "p_baseline", "uplift", "p_value_raw", "p_value_bonferroni",
            "mean_bounce_pct", "median_bounce_pct"]
    surv[cols].to_csv(OUT / f"survivors_v7_highlow_{label}.csv", index=False)
    return scan, surv, cols, M


def main():
    df = pd.read_csv(ART / "btc_4h.csv", parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    T = len(close)
    X_max = max(X_GRID)
    UP_arr = np.array(UP_GRID, float) / 100.0
    print(f"T={T} 4h bars, span {df['timestamp'].iloc[0]} .. {df['timestamp'].iloc[-1]}")
    print(f"Grid: {GRID_SIZE:,} cells.  Bonferroni per-test alpha=0.05 -> {0.05/GRID_SIZE:.3e}")

    print("building SP matrix (trailing N-bar SMA of closes)...")
    sp = build_sp_matrix(close, N_GRID)
    print(f"building forward-HIGH-max tensor (T={T}, X_max={X_max})...")
    fwd_high_max = build_high_forward_max(high, X_max)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", "{:.5g}".format)

    results = {}
    for entry_mode in ("close", "threshold"):
        print(f"\n### entry_mode = {entry_mode} ###")
        scan = run_scan(close, high, low, sp, fwd_high_max, UP_arr, entry_mode)
        scan, surv, cols, M = finalize(scan, entry_mode)
        cmp = scan[(scan["N_days"] == 7) & (scan["PP"] == 9.0) & (scan["UP"] == 1.0) & (scan["X"] == 24)]
        results[entry_mode] = (scan, surv, cols, M, cmp)
        print(f"total cells: {M:,}  |  Bonferroni rejections: {int(scan['reject_bonf_05'].sum()):,}  |  survivors (Bonf & n>=30): {len(surv):,}")
        print(f"\n[{entry_mode}] Top 12 survivors by Bonferroni p-value:")
        print(surv[cols].head(12).to_string(index=False))
        print(f"\n[{entry_mode}] Top 8 survivors by uplift over matched baseline:")
        print(surv.sort_values("uplift", ascending=False)[cols].head(8).to_string(index=False))
        print(f"\n[{entry_mode}] v4-winner geometry (N=7d,PP=9,UP=1,X=24h):")
        print(cmp[cols].to_string(index=False) if len(cmp) else "  (absent)")

    # write summary
    with open(OUT / "summary.txt", "w") as f:
        for entry_mode, (scan, surv, cols, M, cmp) in results.items():
            f.write(f"=== entry_mode = {entry_mode} ===\n")
            f.write(f"total cells: {M}  Bonferroni alpha/M={0.05/M:.3e}\n")
            f.write(f"Bonferroni rejections: {int(scan['reject_bonf_05'].sum())}  survivors(n>=30): {len(surv)}\n")
            f.write("Top 12 survivors by Bonferroni p-value:\n")
            f.write(surv[cols].head(12).to_string(index=False) + "\n")
            f.write("Top 8 survivors by uplift:\n")
            f.write(surv.sort_values("uplift", ascending=False)[cols].head(8).to_string(index=False) + "\n")
            f.write("v4-winner geometry (N=7d,PP=9,UP=1,X=24h):\n")
            f.write((cmp[cols].to_string(index=False) if len(cmp) else "(absent)") + "\n\n")
    print(f"\nartifacts written to {OUT}")


if __name__ == "__main__":
    main()
