"""TP-vs-SL race for top entry-to-max candidates.

For each event at bar t with entry = close[t], walking bar-by-bar forward:
  - If close <= entry * (1 - SL/100) first  ->  STOP HIT, P&L = -SL (approx)
  - If close >= entry * (1 + TP/100) first  ->  TARGET HIT, P&L = +TP
  - If window expires:                      ->  flat-exit at close[t+X], P&L = (close[t+X]/entry - 1)

Reports per (TP, SL):
  - n_events, n_tp_first, n_sl_first, n_timeout
  - hit_rate (target hit before stop)
  - expectancy (avg P&L per trade, simple % return)
  - mean/median P&L
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def race_events(close: np.ndarray, events: np.ndarray, X: int, TP_pct: float, SL_pct: float):
    """For each event, simulate the TP/SL race. Returns DataFrame per event."""
    T = len(close)
    rows = []
    for t in events:
        end = min(t + X + 1, T)
        if end <= t + 1:
            continue
        entry = close[t]
        tp_price = entry * (1 + TP_pct / 100.0)
        sl_price = entry * (1 - SL_pct / 100.0)
        outcome = "timeout"
        pnl = (close[end - 1] / entry - 1) * 100
        days = (end - 1 - t) * 4 / 24
        for k in range(t + 1, end):
            if close[k] <= sl_price:
                outcome = "sl"
                pnl = -SL_pct
                days = (k - t) * 4 / 24
                break
            if close[k] >= tp_price:
                outcome = "tp"
                pnl = TP_pct
                days = (k - t) * 4 / 24
                break
        rows.append(dict(entry_bar=int(t), entry=float(entry), outcome=outcome, pnl_pct=float(pnl), days=float(days)))
    return pd.DataFrame(rows)


def race_summary(events_df: pd.DataFrame, TP: float, SL: float) -> dict:
    if not len(events_df):
        return dict(n=0)
    out = dict(
        TP=TP, SL=SL,
        n=len(events_df),
        n_tp=int((events_df.outcome == "tp").sum()),
        n_sl=int((events_df.outcome == "sl").sum()),
        n_timeout=int((events_df.outcome == "timeout").sum()),
        tp_rate=float((events_df.outcome == "tp").mean()),
        sl_rate=float((events_df.outcome == "sl").mean()),
        expectancy_pct=float(events_df.pnl_pct.mean()),
        median_pnl_pct=float(events_df.pnl_pct.median()),
        max_loss_pct=float(events_df.pnl_pct.min()),
        max_gain_pct=float(events_df.pnl_pct.max()),
        mean_days=float(events_df.days.mean()),
    )
    return out


def scan_tp_sl_grid(close: np.ndarray, sp_row: np.ndarray, PP: float, X: int,
                     TP_grid, SL_grid) -> pd.DataFrame:
    from events_4h import detect_drop_events
    events = detect_drop_events(close, sp_row, PP)
    rows = []
    for TP in TP_grid:
        for SL in SL_grid:
            ev_df = race_events(close, events, X, TP, SL)
            s = race_summary(ev_df, TP, SL)
            rows.append(s)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from precompute_4h import build_sp_matrix
    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    ts = pd.to_datetime(d["timestamp"])

    # Robust winner from v4: N=7 days = 42 bars; PP=9%; X = 6 bars (1 day)
    print("=" * 80)
    print("TP/SL RACE for v4 robust winner: N=7 days, PP=9% drop, X=next 1 day (24h)")
    print("=" * 80)
    N_bars = 42
    PP = 9.0
    X = 6
    sp_row = build_sp_matrix(close, [N_bars])[0]
    TP_grid = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    SL_grid = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
    df = scan_tp_sl_grid(close, sp_row, PP, X, TP_grid, SL_grid)
    pd.set_option("display.width", 200); pd.set_option("display.float_format", "{:.3g}".format)
    print(df.sort_values("expectancy_pct", ascending=False).head(20).to_string(index=False))

    print("\n=== Best per TP (across all SL) ===")
    best = df.loc[df.groupby("TP")["expectancy_pct"].idxmax()]
    print(best.to_string(index=False))

    print("\n=== TP=1.0% (matches discovered UP) -- full SL sweep ===")
    sub = df[df.TP == 1.0].copy()
    print(sub.to_string(index=False))

    # Also: a few longer-window cells worth checking
    print("\n\n" + "=" * 80)
    print("TP/SL RACE for cell at N=2 days, PP=11%, X=2 days (deep-drop, 2-day window)")
    print("=" * 80)
    sp_row = build_sp_matrix(close, [12])[0]
    df2 = scan_tp_sl_grid(close, sp_row, 11.0, 12, [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0], SL_grid)
    print("\n=== Best per TP ===")
    print(df2.loc[df2.groupby("TP")["expectancy_pct"].idxmax()].to_string(index=False))
    print("\n=== TP=3% -- full SL sweep ===")
    print(df2[df2.TP == 3.0].to_string(index=False))

    df.to_parquet(ART / "tp_sl_race_winner.parquet")
    df2.to_parquet(ART / "tp_sl_race_deep.parquet")
