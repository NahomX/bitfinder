"""Drop-event detection for 4h grid. Strict-reset state machine (G5)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def detect_drop_events(close: np.ndarray, sp_row: np.ndarray, PP: float) -> np.ndarray:
    T = len(close)
    thresh_mult = 1.0 - PP / 100.0
    events = []
    armed = True
    first_valid = int(np.argmax(~np.isnan(sp_row))) if np.any(~np.isnan(sp_row)) else T
    for t in range(first_valid, T):
        sp_t = sp_row[t]
        if np.isnan(sp_t):
            continue
        if armed:
            if close[t] <= sp_t * thresh_mult:
                events.append(t)
                armed = False
        else:
            if close[t] >= sp_t:
                armed = True
    return np.array(events, dtype=np.int64)


def detect_all_events(close: np.ndarray, sp: np.ndarray, N_grid: list[int], PP_grid: list[float]) -> dict:
    out = {}
    for i, N in enumerate(N_grid):
        for PP in PP_grid:
            out[(int(N), float(PP))] = detect_drop_events(close, sp[i], float(PP))
    return out


if __name__ == "__main__":
    from grid_4h import N_GRID, PP_GRID
    d = np.load(ART / "precompute_4h.npz", allow_pickle=True)
    close = d["close"]
    sp = d["sp"]
    events = detect_all_events(close, sp, N_GRID, PP_GRID)
    rows = []
    for (N, PP), arr in events.items():
        rows.append({"N": N, "PP": PP, "n_events": len(arr)})
    df = pd.DataFrame(rows).pivot(index="N", columns="PP", values="n_events").fillna(0).astype(int)
    print(f"(N rows, PP cols) -> n_events:")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    # show every 4th PP for readability
    sel = [c for i, c in enumerate(df.columns) if i % 4 == 0]
    print(df[sel].to_string())
    print(f"\ntotal cells: {len(rows)}")
    print(f"cells with >=30 events: {sum(1 for r in rows if r['n_events']>=30)}")
    print(f"cells with >=100 events: {sum(1 for r in rows if r['n_events']>=100)}")
    np.savez_compressed(
        ART / "events_4h.npz",
        **{f"N{int(N)}_PP{float(PP):.1f}".replace(".","p"): arr for (N, PP), arr in events.items()},
    )
