"""TP/SL race on gate-open events only, plus comparison with ungated."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, "src")

ART = Path(__file__).resolve().parent.parent / "artifacts"


def race_events(close: np.ndarray, events: np.ndarray, X: int, TP_pct: float, SL_pct: float):
    T = len(close)
    rows = []
    for t in events:
        end = min(t + X + 1, T)
        if end <= t + 1: continue
        entry = close[t]
        tp_price = entry * (1 + TP_pct / 100.0)
        sl_price = entry * (1 - SL_pct / 100.0)
        outcome = "timeout"
        pnl = (close[end - 1] / entry - 1) * 100
        days = (end - 1 - t) * 4 / 24
        for k in range(t + 1, end):
            if close[k] <= sl_price:
                outcome = "sl"; pnl = -SL_pct; days = (k - t) * 4 / 24; break
            if close[k] >= tp_price:
                outcome = "tp"; pnl = TP_pct; days = (k - t) * 4 / 24; break
        rows.append(dict(outcome=outcome, pnl_pct=float(pnl), days=float(days)))
    return pd.DataFrame(rows)


def summary(events_df: pd.DataFrame, TP: float, SL: float, n_events: int) -> dict:
    if not len(events_df):
        return dict(TP=TP, SL=SL, n=0)
    return dict(
        TP=TP, SL=SL, n=len(events_df),
        n_tp=int((events_df.outcome == "tp").sum()),
        n_sl=int((events_df.outcome == "sl").sum()),
        n_to=int((events_df.outcome == "timeout").sum()),
        tp_rate=float((events_df.outcome == "tp").mean()),
        sl_rate=float((events_df.outcome == "sl").mean()),
        expectancy_pct=float(events_df.pnl_pct.mean()),
        median_pnl=float(events_df.pnl_pct.median()),
        mean_hold_days=float(events_df.days.mean()),
    )


def main():
    from precompute_4h import build_sp_matrix
    from events_4h import detect_drop_events
    from run_v6_gate import build_daily_and_gate

    d = np.load(ART / "precompute_v3.npz", allow_pickle=True)
    close = d["close"].astype(float)
    ts = pd.DatetimeIndex(d["timestamp"])

    gate_4h, _, _, _ = build_daily_and_gate(close, ts, 200)
    N_bars, PP, X = 42, 9.0, 6
    sp_row = build_sp_matrix(close, [N_bars])[0]
    events_all = detect_drop_events(close, sp_row, PP)
    events_open = events_all[gate_4h[events_all]]
    events_closed = events_all[~gate_4h[events_all]]
    print(f"events: all={len(events_all)}, gate-open={len(events_open)}, gate-closed={len(events_closed)}")

    TP_grid = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    SL_grid = [1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0]

    print("\n========== UNGATED (all 74 events) ==========")
    rows = []
    for TP in TP_grid:
        for SL in SL_grid:
            df = race_events(close, events_all, X, TP, SL)
            rows.append(summary(df, TP, SL, len(events_all)))
    ungated_df = pd.DataFrame(rows)
    best_ungated = ungated_df.sort_values("expectancy_pct", ascending=False).head(8)
    pd.set_option("display.width", 200); pd.set_option("display.float_format", "{:.3g}".format)
    print("Top 8 TP/SL combos by expectancy:")
    print(best_ungated.to_string(index=False))

    print("\n========== GATED (gate-open 35 events) ==========")
    rows = []
    for TP in TP_grid:
        for SL in SL_grid:
            df = race_events(close, events_open, X, TP, SL)
            rows.append(summary(df, TP, SL, len(events_open)))
    gated_df = pd.DataFrame(rows)
    best_gated = gated_df.sort_values("expectancy_pct", ascending=False).head(8)
    print("Top 8 TP/SL combos by expectancy:")
    print(best_gated.to_string(index=False))

    print("\n========== Side-by-side: best comparable variants ==========")
    print("Same (TP, SL) — ungated vs gated:")
    interesting = [(1.0, 5.0), (1.5, 2.0), (2.0, 2.0), (3.0, 3.0), (5.0, 2.0)]
    print(f"{'(TP,SL)':<10} {'ung_n':>6} {'ung_hit':>8} {'ung_exp':>9} {'gat_n':>6} {'gat_hit':>8} {'gat_exp':>9}")
    for TP, SL in interesting:
        u = ungated_df[(ungated_df.TP == TP) & (ungated_df.SL == SL)].iloc[0]
        g = gated_df[(gated_df.TP == TP) & (gated_df.SL == SL)].iloc[0]
        print(f"({TP},{SL})        {int(u.n):>6} {u.tp_rate:>8.3f} {u.expectancy_pct:>9.3f} {int(g.n):>6} {g.tp_rate:>8.3f} {g.expectancy_pct:>9.3f}")

    ungated_df.to_parquet(ART / "tp_sl_ungated.parquet")
    gated_df.to_parquet(ART / "tp_sl_gated.parquet")

    # Annualized rough expectancy
    print("\n========== Rough annualization (9.3 years) ==========")
    years = 9.32
    for variant_label, df, n in [
        ("Ungated TP=5/SL=2", ungated_df, len(events_all)),
        ("Gated   TP=5/SL=2", gated_df, len(events_open)),
        ("Ungated TP=1/SL=5", ungated_df, len(events_all)),
        ("Gated   TP=1/SL=5", gated_df, len(events_open)),
    ]:
        if "TP=5/SL=2" in variant_label:
            row = df[(df.TP == 5) & (df.SL == 2)].iloc[0]
        else:
            row = df[(df.TP == 1) & (df.SL == 5)].iloc[0]
        trades_per_year = n / years
        exp_per_trade = row.expectancy_pct
        # after fees ~0.20%
        net = exp_per_trade - 0.20
        annual = trades_per_year * net
        print(f"  {variant_label}: {trades_per_year:.1f} trades/yr, expectancy {exp_per_trade:.3f}% gross / "
              f"{net:.3f}% net per trade, ~{annual:.2f}%/yr ungeared")


if __name__ == "__main__":
    main()
