"""v3 grid. N expressed in DAYS, then converted to 4h-bar count for the engine.

Anchor rolling-average windows (days):
  - daily resolution from 1 to 30 days (every integer)
  - then longer-context anchors 60, 90, 120, 180, 240 days
"""
import numpy as np

BARS_PER_DAY = 6  # 4h bars

# N in days
N_DAYS = list(range(1, 31)) + [45, 60, 90, 120, 180, 240]
# Convert to 4h-bar count
N_GRID = [d * BARS_PER_DAY for d in N_DAYS]
# Map back for reporting
N_BARS_TO_DAYS = {n: d for n, d in zip(N_GRID, N_DAYS)}

PP_GRID = list(np.arange(1.0, 20.5, 0.5).round(2))  # 1.0..20.0 step 0.5 -> 39
UP_GRID = list(np.arange(0.5, 20.5, 0.5).round(2))  # 0.5..20.0 step 0.5 -> 40

# X bounce-window grid in 4h bars
X_GRID = [1, 2, 3, 6, 12, 24, 48, 96, 168]
X_HOURS = [b * 4 for b in X_GRID]   # = [4h, 8h, 12h, 1d, 2d, 4d, 8d, 16d, 28d]
X_LABEL = {1: "4h", 2: "8h", 3: "12h", 6: "1d", 12: "2d", 24: "4d", 48: "8d", 96: "16d", 168: "28d"}

GRID_SIZE = len(N_GRID) * len(PP_GRID) * len(UP_GRID) * len(X_GRID)


def n_label(n_bars: int) -> str:
    return f"{N_BARS_TO_DAYS.get(n_bars, n_bars * 4 / 24):.0f}d"


def x_label(x_bars: int) -> str:
    return X_LABEL.get(x_bars, f"{x_bars*4}h")


if __name__ == "__main__":
    print(f"N values (days): {N_DAYS}")
    print(f"N values (4h-bars): {N_GRID}")
    print(f"PP grid: {len(PP_GRID)} values from {PP_GRID[0]} to {PP_GRID[-1]}")
    print(f"UP grid: {len(UP_GRID)} values from {UP_GRID[0]} to {UP_GRID[-1]}")
    print(f"X grid (4h-bars): {X_GRID} -> {[X_LABEL[x] for x in X_GRID]}")
    print(f"Total cells: {GRID_SIZE:,}")
