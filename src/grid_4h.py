"""Grid definitions for the 4h scan."""
import numpy as np

# All windows expressed in 4-hour bars.
# 1 bar = 4h. 6 bars = 1d. 168 bars = 28d.
N_GRID = [6, 12, 24, 48, 96, 168, 360, 720, 1080, 1440]
# = [1d, 2d, 4d, 8d, 16d, 28d, 60d, 120d, 180d, 240d]

# Drop and bounce thresholds in 0.5% steps
PP_GRID = list(np.arange(1.0, 20.5, 0.5).round(2))      # 1.0 .. 20.0 -> 39 values
UP_GRID = list(np.arange(0.5, 20.5, 0.5).round(2))      # 0.5 .. 20.0 -> 40 values

# Bounce windows in 4h bars (very short to ~month)
X_GRID = [1, 2, 3, 6, 12, 24, 48, 96, 168]
# = [4h, 8h, 12h, 1d, 2d, 4d, 8d, 16d, 28d]

# Total cells
GRID_SIZE = len(N_GRID) * len(PP_GRID) * len(UP_GRID) * len(X_GRID)

# Useful labels for bar count -> human-readable
def bars_to_human(b: int) -> str:
    hours = b * 4
    if hours < 24:
        return f"{hours}h"
    days = hours / 24
    if days < 2:
        return f"{days:.1f}d"
    return f"{int(round(days))}d"
