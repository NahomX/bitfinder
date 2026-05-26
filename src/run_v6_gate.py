"""v6: 200-day daily SMA macro regime gate applied to the v4 winner cell.

Gate construction (strictly trailing, no peeking):
  1. From 4h closes, build daily bars: for each calendar day, last 4h close = daily close.
  2. Compute SMA_200_daily strictly trailing: SMA_t = mean(daily_close[t-200 : t]).
  3. For each 4h bar timestamp ts, find the most recent COMPLETED daily bar
     (i.e., daily bar whose date < ts.date() OR whose date == ts.date() but ts is
     past 00:00 UTC of next day — for safety use yesterday's daily close).
  4. Gate is "OPEN" iff most_recent_daily_close > SMA_200_daily_at_that_day.
  5. The 4h drop signal is taken only when the gate is OPEN.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def build_daily_and_gate(close_4h: np.ndarray, ts_4h: pd.DatetimeIndex, sma_window_days: int = 200):
    df_4h = pd.DataFrame({"ts": ts_4h, "close": close_4h})
    df_4h["date"] = df_4h["ts"].dt.normalize()
    # last 4h close per day = daily close
    daily = df_4h.groupby("date").agg(daily_close=("close", "last")).reset_index()
    # strictly-trailing daily SMA
    daily["sma200"] = daily["daily_close"].shift(1).rolling(sma_window_days, min_periods=sma_window_days).mean()
    # gate flag at each daily index (using YESTERDAY's daily close vs YESTERDAY's strictly-trailing SMA)
    daily["yest_close"] = daily["daily_close"].shift(1)
    daily["yest_sma"] = daily["sma200"]  # already shift(1) inside rolling
    daily["gate_open"] = daily["yest_close"] > daily["yest_sma"]
    daily["gate_open"] = daily["gate_open"].fillna(False)
    # map back to 4h bars: each 4h bar inherits gate from its date row
    gate_lookup = daily.set_index("date")["gate_open"].to_dict()
    sma_lookup = daily.set_index("date")["yest_sma"].to_dict()
    yc_lookup = daily.set_index("date")["yest_close"].to_dict()
    gate_4h = np.array([gate_lookup.get(d, False) for d in df_4h["date"]])
    sma_4h = np.array([sma_lookup.get(d, np.nan) for d in df_4h["date"]])
    yc_4h = np.array([yc_lookup.get(d, np.nan) for d in df_4h["date"]])
    return gate_4h, sma_4h, yc_4h, daily


def main():
    import sys; sys.path.insert(0, "src")
    from precompute_4h import build_sp_matrix
    from events_4h import detect_drop_events
    from validate_v4 import bootstrap_ci
    from scipy.stats import binom

    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    ts = pd.DatetimeIndex(d["timestamp"])
    max_rec = d["max_rec"]
    T = len(close)

    print("Building daily series + 200-day SMA gate...")
    gate_4h, sma_4h, yc_4h, daily = build_daily_and_gate(close, ts, 200)
    daily.to_csv(ART / "daily_bars.csv", index=False)
    print(f"  daily bars: {len(daily)}, first SMA-valid day: {daily.loc[daily.sma200.notna(),'date'].iloc[0].date()}")
    print(f"  4h bars with gate-open: {gate_4h.sum()} ({100*gate_4h.mean():.1f}%)")
    print(f"  4h bars with gate-closed: {(~gate_4h).sum()} ({100*(~gate_4h).mean():.1f}%)")

    # v4 winner: N=7d SMA, PP=9%, UP=1%, X=1d
    N_bars, PP, UP, X = 42, 9.0, 1.0, 6
    sp_row = build_sp_matrix(close, [N_bars])[0]
    events_all = detect_drop_events(close, sp_row, PP)
    ev_max_rec = max_rec[events_all, X-1]
    succ_full = (ev_max_rec - 1 >= UP/100.0).astype(int)
    gate_at_event = gate_4h[events_all]
    event_ts = ts[events_all]

    print(f"\n=== v4 winner cell: N=7d SMA, PP=9%, UP=1%, X=1d ===")
    print(f"Total lifetime events: {len(events_all)}")
    print(f"  successes: {int(succ_full.sum())} ({succ_full.mean():.3f})")
    print(f"  gate-open events: {int(gate_at_event.sum())}, gate-closed: {int((~gate_at_event).sum())}")
    print()
    print(f"--- GATE-OPEN events only (BTC > 200d-SMA at signal time) ---")
    sopen = succ_full[gate_at_event]
    print(f"  n={len(sopen)}, successes={int(sopen.sum())}, hit_rate={sopen.mean():.3f}")
    if len(sopen):
        lo, hi = bootstrap_ci(sopen, n_iter=2000, block_mean=12.0, seed=42)
        print(f"  95% block-bootstrap CI: [{lo:.3f}, {hi:.3f}]")
    print()
    print(f"--- GATE-CLOSED events only (BTC < 200d-SMA at signal time) ---")
    sclo = succ_full[~gate_at_event]
    print(f"  n={len(sclo)}, successes={int(sclo.sum())}, hit_rate={sclo.mean():.3f}")
    print()

    # Cross-cut: gated AND by period
    def in_train(t):
        return (t < pd.Timestamp("2020-01-01")) or (pd.Timestamp("2022-01-01") <= t < pd.Timestamp("2024-05-01"))
    def in_ho1(t):
        return pd.Timestamp("2020-01-01") <= t < pd.Timestamp("2022-01-01")
    def in_ho2(t):
        return t >= pd.Timestamp("2024-05-01")
    period = np.array([
        "TRAIN" if in_train(t) else ("HO1_2020-2021" if in_ho1(t) else ("HO2_2024+" if in_ho2(t) else "OTHER"))
        for t in event_ts
    ])
    print("=== Cross-cut: events x (gate state) x (period) ===")
    print(f'{"":15} {"all_n":>6} {"all_hit":>8} {"open_n":>6} {"open_hit":>8} {"closed_n":>8} {"closed_hit":>10}')
    for p in ["TRAIN", "HO1_2020-2021", "HO2_2024+"]:
        msk = period == p
        n_all = int(msk.sum())
        s_all = int(succ_full[msk].sum())
        open_msk = msk & gate_at_event
        closed_msk = msk & ~gate_at_event
        n_o = int(open_msk.sum()); s_o = int(succ_full[open_msk].sum())
        n_c = int(closed_msk.sum()); s_c = int(succ_full[closed_msk].sum())
        ra = s_all/n_all if n_all else 0
        ro = s_o/n_o if n_o else 0
        rc = s_c/n_c if n_c else 0
        print(f"{p:15} {n_all:>6} {ra:>8.3f} {n_o:>6} {ro:>8.3f} {n_c:>8} {rc:>10.3f}")
    # Lifetime row
    n_all = len(events_all); s_all = int(succ_full.sum())
    n_o = int(gate_at_event.sum()); s_o = int(succ_full[gate_at_event].sum())
    n_c = int((~gate_at_event).sum()); s_c = int(succ_full[~gate_at_event].sum())
    print(f"{'LIFETIME':15} {n_all:>6} {s_all/n_all:>8.3f} {n_o:>6} {s_o/n_o:>8.3f} {n_c:>8} {s_c/n_c:>10.3f}")

    # List the failures: were they gate-open or gate-closed?
    failures = ~succ_full.astype(bool)
    print()
    print(f"=== ALL 14 HISTORICAL FAILURES — gate state ===")
    print(f"{'date':<22} {'price':>10} {'sma_200':>10} {'gate':>8} {'next_24h_max':>14}")
    for i, t in enumerate(events_all):
        if not succ_full[i]:
            end = min(t + X + 1, T)
            mx = float(close[t+1:end].max())
            ret = (mx/close[t] - 1) * 100
            print(f"{str(event_ts[i]):<22} {close[t]:>10.1f} {sma_4h[t]:>10.1f} {'OPEN' if gate_at_event[i] else 'CLOSED':>8} {ret:>13.2f}%")

    # Save gated success array for TP/SL race
    out_events = pd.DataFrame({
        "ts": event_ts,
        "bar_index": events_all,
        "entry_price": close[events_all],
        "gate_open": gate_at_event,
        "success_1pct_24h": succ_full,
        "yest_daily_close": yc_4h[events_all],
        "yest_sma200_daily": sma_4h[events_all],
    })
    out_events.to_csv(ART / "v4winner_events_with_gate.csv", index=False)
    print(f"\nSaved per-event gate info to artifacts/v4winner_events_with_gate.csv")


if __name__ == "__main__":
    main()
