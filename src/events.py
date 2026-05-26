"""Drop-event detection via armed/triggered state machine (G5).

Strict reset rule: after a drop event at bar t, no new drop is recorded for the
same (N, PP) until close has returned to >= SP_N. We track this strictly:
after we fire at t, we wait until close[t'] >= SP[t'] for some t' >= t, then
reset to 'armed'.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"


def detect_drop_events(close: np.ndarray, sp_row: np.ndarray, PP: float) -> np.ndarray:
    """Returns array of bar indices where drop events fire for the given (N implicit via sp_row, PP)."""
    T = len(close)
    thresh_mult = 1.0 - PP / 100.0
    events = []
    armed = True
    # First valid bar is the first non-NaN sp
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
            # waiting for return to SP
            if close[t] >= sp_t:
                armed = True
    return np.array(events, dtype=np.int64)


def detect_all_events(close: np.ndarray, sp: np.ndarray, N_grid: list[int], PP_grid: list[float]) -> dict:
    """Returns dict[(N, PP)] -> np.ndarray of event bar indices."""
    out = {}
    for i, N in enumerate(N_grid):
        for PP in PP_grid:
            out[(int(N), float(PP))] = detect_drop_events(close, sp[i], PP)
    return out


if __name__ == "__main__":
    d = np.load(ART / "precompute.npz", allow_pickle=True)
    close = d["close"]
    sp = d["sp"]
    N_grid = list(d["N_grid"])
    PP_grid = list(d["PP_grid"])
    events = detect_all_events(close, sp, N_grid, PP_grid)
    print("(N, PP) -> n_events:")
    rows = []
    for (N, PP), arr in events.items():
        rows.append({"N": N, "PP": PP, "n_events": len(arr)})
    df = pd.DataFrame(rows).pivot(index="N", columns="PP", values="n_events")
    print(df.to_string())
    # Save events
    np.savez_compressed(
        ART / "events.npz",
        **{f"N{int(N)}_PP{int(PP)}": arr for (N, PP), arr in events.items()},
    )
