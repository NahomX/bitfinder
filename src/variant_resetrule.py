"""VARIANT v7: Alternative reset rule -- "window_expiry".

Baseline reset ("return_to_sp", src/events_4h.py): after a drop event fires at
bar t, the state machine stays disarmed until close[u] >= SP[u] at some bar u>t.
This suppresses "echo" events during extended downtrends.

This variant implements the LOOSER "window_expiry" reset:
  after a drop event fires at bar t, the state machine re-arms at bar t+X+1
  (i.e. as soon as the X-bar bounce-evaluation window has fully expired),
  regardless of whether price has returned to SP. A new event fires at the
  first re-armed bar whose close still satisfies close <= SP*(1-PP/100).

SUBTLETY: because the re-arm offset (X+1) depends on X, the event set is no
longer shared across X for a given (N, PP). Events are detected PER (N, PP, X).

Methodology otherwise identical to scan_v4_entry.py:
  - Anchor SP = strictly-trailing N-day SMA of 4h closes (precomputed `sp`).
  - Drop event fires when close[t] <= SP[t]*(1-PP/100).
  - Bounce metric = entry-to-max: max_rec[t, X-1] >= 1+UP/100.
  - Baseline = unconditional P(max forward return >= UP within X bars).
  - One-sided binomial test, Bonferroni correction across the full grid.

PERFORMANCE: each event set (strict per (N,PP); window_expiry per (N,PP,X))
is detected EXACTLY ONCE and cached, then reused for the scan, the count
comparison and the extra-event quality analysis.

Outputs -> artifacts/v7_resetrule/.
"""
from __future__ import annotations
import sys, time, json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binom

SRC = Path(__file__).resolve().parent
ART = SRC.parent / "artifacts"
OUT = ART / "v7_resetrule"
sys.path.insert(0, str(SRC))

from grid_v3 import N_GRID, PP_GRID, UP_GRID, X_GRID, GRID_SIZE, N_BARS_TO_DAYS
from precompute_4h import build_baseline_cdf
from correct_4h import apply_corrections


def detect_strict(close, sp_row, PP):
    """Strict 'return_to_sp' reset -- identical logic to src/events_4h.py."""
    T = len(close)
    thresh_mult = 1.0 - PP / 100.0
    events = []
    armed = True
    valid = ~np.isnan(sp_row)
    if not valid.any():
        return np.array([], dtype=np.int64)
    first_valid = int(np.argmax(valid))
    for t in range(first_valid, T):
        sp_t = sp_row[t]
        if sp_t != sp_t:  # NaN
            continue
        if armed:
            if close[t] <= sp_t * thresh_mult:
                events.append(t)
                armed = False
        else:
            if close[t] >= sp_t:
                armed = True
    return np.array(events, dtype=np.int64)


def detect_window_expiry(close, sp_row, PP, X):
    """window_expiry reset: re-arm X+1 bars after the firing bar.

    State machine:
      - armed: if close[t] <= SP[t]*(1-PP/100) -> fire event at t, set
        rearm_at = t + X + 1, disarm.
      - disarmed: on the first bar t with t >= rearm_at the machine re-arms
        and may fire immediately if the drop condition still holds.
    Re-arm is purely index-based; a NaN-SP bar cannot fire but does not
    affect the re-arm clock.
    """
    T = len(close)
    thresh_mult = 1.0 - PP / 100.0
    events = []
    armed = True
    rearm_at = 0
    valid = ~np.isnan(sp_row)
    if not valid.any():
        return np.array([], dtype=np.int64)
    first_valid = int(np.argmax(valid))
    for t in range(first_valid, T):
        if not armed:
            if t >= rearm_at:
                armed = True
            else:
                continue
        sp_t = sp_row[t]
        if sp_t != sp_t:  # NaN
            continue
        if close[t] <= sp_t * thresh_mult:
            events.append(t)
            armed = False
            rearm_at = t + X + 1
    return np.array(events, dtype=np.int64)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    sp = d["sp"]
    max_rec = d["max_rec"]
    timestamp = d["timestamp"]
    baseline_unc = build_baseline_cdf(close, X_GRID, UP_GRID, max_rec)
    UP_arr = np.array(UP_GRID) / 100.0

    print(f"T={len(close)} 4h bars  span {timestamp[0]} .. {timestamp[-1]}",
          flush=True)
    print(f"Grid: {GRID_SIZE:,} cells  Bonferroni per-test alpha = "
          f"{0.05/GRID_SIZE:.3e}", flush=True)

    # ---- detect ALL event sets exactly once ----------------------------
    t0 = time.time()
    strict_ev = {}        # (ni, PP) -> event idx array
    strict_set = {}       # (ni, PP) -> set of event idx
    for ni in range(len(N_GRID)):
        sp_row = sp[ni]
        for PP in PP_GRID:
            ev = detect_strict(close, sp_row, float(PP))
            strict_ev[(ni, float(PP))] = ev
            strict_set[(ni, float(PP))] = set(ev.tolist())
    print(f"strict events detected ({len(strict_ev)} cells) "
          f"in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    we_ev = {}            # (ni, PP, X) -> event idx array
    for ni in range(len(N_GRID)):
        sp_row = sp[ni]
        for PP in PP_GRID:
            for X in X_GRID:
                we_ev[(ni, float(PP), int(X))] = detect_window_expiry(
                    close, sp_row, float(PP), int(X))
    print(f"window_expiry events detected ({len(we_ev)} cells) "
          f"in {time.time()-t0:.1f}s", flush=True)

    # ---- event-count comparison ----------------------------------------
    cmp_rows = []
    for (ni, PP, X), ev in we_ev.items():
        N = int(N_GRID[ni])
        nstrict = len(strict_ev[(ni, PP)])
        cmp_rows.append(dict(N=N, N_days=N_BARS_TO_DAYS.get(N, N), PP=PP, X=X,
                             n_strict=nstrict, n_window_expiry=len(ev),
                             extra=len(ev) - nstrict))
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_parquet(OUT / "event_count_comparison.parquet")

    # ---- full window_expiry scan ---------------------------------------
    t0 = time.time()
    rows = []
    for ni in range(len(N_GRID)):
        N = int(N_GRID[ni])
        for PP in PP_GRID:
            for xi, X in enumerate(X_GRID):
                events = we_ev[(ni, float(PP), int(X))]
                p_bases = baseline_unc[xi]
                if len(events):
                    col = max_rec[events, X - 1]
                    col = col[~np.isnan(col)]
                else:
                    col = np.array([])
                n = len(col)
                if n == 0:
                    for ui, UP in enumerate(UP_GRID):
                        rows.append(dict(
                            N=N, PP=float(PP), UP=float(UP), X=int(X),
                            n_events=0, n_success=0, p_conditional=np.nan,
                            p_baseline=float(p_bases[ui]), p_value_raw=1.0,
                            mean_bounce_entry_pct=np.nan,
                            median_bounce_entry_pct=np.nan))
                    continue
                vals = col - 1.0
                k_succ = (vals[:, None] >= UP_arr[None, :]).sum(axis=0)
                p_cond = k_succ / n
                p_vals = np.clip(1.0 - binom.cdf(k_succ - 1, n, p_bases),
                                 0.0, 1.0)
                mean_b = float(vals.mean()) * 100
                median_b = float(np.median(vals)) * 100
                for ui, UP in enumerate(UP_GRID):
                    rows.append(dict(
                        N=N, PP=float(PP), UP=float(UP), X=int(X),
                        n_events=n, n_success=int(k_succ[ui]),
                        p_conditional=float(p_cond[ui]),
                        p_baseline=float(p_bases[ui]),
                        p_value_raw=float(p_vals[ui]),
                        mean_bounce_entry_pct=mean_b,
                        median_bounce_entry_pct=median_b))
    df = pd.DataFrame(rows)
    print(f"window_expiry scan done in {time.time()-t0:.1f}s, "
          f"{len(df):,} rows", flush=True)
    df = apply_corrections(df, alpha=0.05)
    df["uplift"] = df["p_conditional"] - df["p_baseline"]
    df["N_days"] = df["N"].map(lambda n: N_BARS_TO_DAYS.get(n, n))
    df.to_parquet(OUT / "scan_window_expiry_corrected.parquet")

    # ---- strict-reset scan, SAME baseline (apples-to-apples) -----------
    # X-shared strict events -> scan over all (N,PP,UP,X).
    t0 = time.time()
    srows = []
    for ni in range(len(N_GRID)):
        N = int(N_GRID[ni])
        for PP in PP_GRID:
            events = strict_ev[(ni, float(PP))]
            for xi, X in enumerate(X_GRID):
                p_bases = baseline_unc[xi]
                if len(events):
                    col = max_rec[events, X - 1]
                    col = col[~np.isnan(col)]
                else:
                    col = np.array([])
                n = len(col)
                if n == 0:
                    for ui, UP in enumerate(UP_GRID):
                        srows.append(dict(
                            N=N, PP=float(PP), UP=float(UP), X=int(X),
                            n_events=0, n_success=0, p_conditional=np.nan,
                            p_baseline=float(p_bases[ui]), p_value_raw=1.0))
                    continue
                vals = col - 1.0
                k_succ = (vals[:, None] >= UP_arr[None, :]).sum(axis=0)
                p_cond = k_succ / n
                p_vals = np.clip(1.0 - binom.cdf(k_succ - 1, n, p_bases),
                                 0.0, 1.0)
                for ui, UP in enumerate(UP_GRID):
                    srows.append(dict(
                        N=N, PP=float(PP), UP=float(UP), X=int(X),
                        n_events=n, n_success=int(k_succ[ui]),
                        p_conditional=float(p_cond[ui]),
                        p_baseline=float(p_bases[ui]),
                        p_value_raw=float(p_vals[ui])))
    strict_df = pd.DataFrame(srows)
    strict_df = apply_corrections(strict_df, alpha=0.05)
    strict_df["uplift"] = strict_df["p_conditional"] - strict_df["p_baseline"]
    strict_df.to_parquet(OUT / "scan_strict_corrected.parquet")
    print(f"strict scan done in {time.time()-t0:.1f}s", flush=True)

    # ---- summaries ------------------------------------------------------
    n_bonf = int(df["reject_bonf_05"].sum())
    n_bh = int(df["reject_bh_05"].sum())
    surv = df[df["reject_bonf_05"] & (df["n_events"] >= 30)
              & (df["p_conditional"] >= 0.80)].copy()
    s_bonf = int(strict_df["reject_bonf_05"].sum())
    s_surv = strict_df[strict_df["reject_bonf_05"]
                       & (strict_df["n_events"] >= 30)
                       & (strict_df["p_conditional"] >= 0.80)]
    print(f"\nwindow_expiry: Bonf reject={n_bonf}  BH reject={n_bh}  "
          f"survivors(n>=30,p>=.80)={len(surv)}", flush=True)
    print(f"strict       : Bonf reject={s_bonf}  "
          f"survivors(n>=30,p>=.80)={len(s_surv)}", flush=True)

    cols = ["N", "N_days", "PP", "UP", "X", "n_events", "n_success",
            "p_conditional", "p_baseline", "uplift", "p_value_raw",
            "p_value_bonferroni"]
    top = df[df["n_events"] >= 30].sort_values("p_value_bonferroni").head(15)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", "{:.5g}".format)
    print("\nTop 15 window_expiry cells (n>=30) by Bonferroni p:")
    print(top[cols].to_string(index=False), flush=True)
    top.to_csv(OUT / "top_cells_window_expiry.csv", index=False)

    # representative cells incl. the established v4 winner N=7d,PP=9,UP=1,X=24
    rep = [(42, 9.0, 1.0, 6), (42, 9.0, 1.0, 24), (42, 9.0, 2.0, 24),
           (60, 5.0, 1.0, 24), (12, 12.0, 1.0, 12), (180, 7.0, 1.0, 24)]
    rep_rows = []
    for (N, PP, UP, X) in rep:
        rr = dict(N=N, N_days=N_BARS_TO_DAYS.get(N, N), PP=PP, UP=UP, X=X)
        w = df[(df.N == N) & (df.PP == PP) & (df.UP == UP) & (df.X == X)]
        s = strict_df[(strict_df.N == N) & (strict_df.PP == PP)
                      & (strict_df.UP == UP) & (strict_df.X == X)]
        if len(w):
            r = w.iloc[0]
            rr.update(n_we=int(r.n_events), p_cond_we=float(r.p_conditional),
                      pbonf_we=float(r.p_value_bonferroni))
        if len(s):
            r = s.iloc[0]
            rr.update(n_strict=int(r.n_events),
                      p_cond_strict=float(r.p_conditional),
                      pbonf_strict=float(r.p_value_bonferroni))
        rep_rows.append(rr)
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(OUT / "representative_cells.csv", index=False)
    print("\nRepresentative cells (strict vs window_expiry):")
    print(rep_df.to_string(index=False), flush=True)

    # ---- extra-event quality (UP=1%) -----------------------------------
    # extra = window_expiry events NOT in the strict set; shared = in both.
    UP_FIX = 1.0
    thr = 1.0 + UP_FIX / 100.0
    qual_rows = []
    for ni in range(len(N_GRID)):
        N = int(N_GRID[ni])
        for PP in PP_GRID:
            s_set = strict_set[(ni, float(PP))]
            s_arr = strict_ev[(ni, float(PP))]
            for X in X_GRID:
                w_arr = we_ev[(ni, float(PP), int(X))]
                wl = w_arr.tolist()
                extra = np.array([e for e in wl if e not in s_set],
                                 dtype=np.int64)
                shared = np.array([e for e in wl if e in s_set],
                                  dtype=np.int64)

                def _rate(evs):
                    if len(evs) == 0:
                        return (0, np.nan)
                    c = max_rec[evs, X - 1]
                    c = c[~np.isnan(c)]
                    if len(c) == 0:
                        return (0, np.nan)
                    return (len(c), float((c >= thr).mean()))

                n_st, r_st = _rate(s_arr)
                n_we, r_we = _rate(w_arr)
                n_sh, r_sh = _rate(shared)
                n_ex, r_ex = _rate(extra)
                qual_rows.append(dict(
                    N=N, N_days=N_BARS_TO_DAYS.get(N, N), PP=float(PP),
                    X=int(X), UP=UP_FIX,
                    n_strict=n_st, p_strict=r_st,
                    n_window_expiry=n_we, p_window_expiry=r_we,
                    n_shared=n_sh, p_shared=r_sh,
                    n_extra=n_ex, p_extra=r_ex))
    qual_df = pd.DataFrame(qual_rows)
    qual_df.to_parquet(OUT / "extra_event_quality_UP1.parquet")

    mask = (qual_df.n_extra >= 20) & (qual_df.n_strict >= 20)
    agg = qual_df[mask]
    if len(agg):
        def _pooled(ncol, pcol):
            n = agg[ncol].to_numpy(dtype=float)
            p = agg[pcol].to_numpy(dtype=float)
            g = ~np.isnan(p)
            return float((n[g] * p[g]).sum() / n[g].sum())
        quality = dict(
            n_cells_compared=int(len(agg)),
            pooled_p_strict=_pooled("n_strict", "p_strict"),
            pooled_p_shared=_pooled("n_shared", "p_shared"),
            pooled_p_extra=_pooled("n_extra", "p_extra"),
            mean_p_strict=float(agg.p_strict.mean()),
            mean_p_shared=float(agg.p_shared.mean()),
            mean_p_extra=float(agg.p_extra.mean()),
            mean_extra_minus_strict=float((agg.p_extra
                                           - agg.p_strict).mean()))
        quality["pooled_extra_minus_strict"] = (quality["pooled_p_extra"]
                                                - quality["pooled_p_strict"])
    else:
        quality = dict(note="no cells with n_extra>=20 and n_strict>=20")
    print("\nExtra-event quality (pooled across comparable cells, UP=1%):")
    print(json.dumps(quality, indent=2), flush=True)

    summary = dict(
        grid_size=int(GRID_SIZE),
        bonferroni_alpha_per_test=0.05 / GRID_SIZE,
        total_events_strict=int(sum(len(v) for v in strict_ev.values())),
        total_events_window_expiry_summed_over_X=int(
            sum(len(v) for v in we_ev.values())),
        window_expiry_bonf_reject=n_bonf,
        window_expiry_bh_reject=n_bh,
        window_expiry_survivors_n30_p80=int(len(surv)),
        strict_bonf_reject=s_bonf,
        strict_survivors_n30_p80=int(len(s_surv)),
        extra_event_quality=quality,
    )
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSummary:")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"\nArtifacts written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
