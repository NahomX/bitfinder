"""Local-level Kalman filter in log-space, parameterized by steady-state gain K.

Model:
  x[t] = x[t-1] + w[t],   w ~ N(0, Q)        # latent log-fair-price
  z[t] = x[t]   + v[t],   v ~ N(0, R)        # observed log(close[t])

The steady-state Kalman gain K depends on the ratio sigma^2 = Q/R:
  K_ss satisfies  K_ss = (P+Q)/(P+Q+R)  with  P = (1-K_ss)(P+Q)
  Solving: K_ss = (sigma^2 + sqrt(sigma^4 + 4*sigma^2)) / 2,
  where sigma^2 is in units of R, i.e. sigma^2 = Q/R.

We just parameterize directly by K_ss in (0, 1), bypassing Q/R.
The half-life in bars is log(0.5) / log(1 - K_ss).
"""
from __future__ import annotations
import numpy as np


def kalman_loglevel(close: np.ndarray, K_grid: list[float]) -> np.ndarray:
    """Return SP[i, t] = exp(filtered log-level at end of bar t-1).

    For each K in K_grid, we run a steady-state Kalman recursion on log(close).
    Strictly trailing: SP[t] uses information up to and including bar t-1.

    Shape: (len(K_grid), T). The first bar's SP is NaN (no history).
    """
    T = len(close)
    log_z = np.log(close)
    out = np.full((len(K_grid), T), np.nan)
    for i, K in enumerate(K_grid):
        # Initialize with the first observation
        x = log_z[0]  # filtered estimate after observing bar 0
        for t in range(1, T):
            # Predict + update: predicted = x (random walk); update with z[t]
            # x_new = x_pred + K * (z[t] - x_pred) = x + K*(z[t] - x)
            # The "anchor for bar t" is x BEFORE observing bar t — i.e., the filtered
            # estimate from prior bar carried forward.
            out[i, t] = np.exp(x)  # strictly trailing: x is post-update of bar t-1
            x = x + K * (log_z[t] - x)
    return out


def half_life(K: float) -> float:
    return float(np.log(0.5) / np.log(1.0 - K)) if K not in (0.0, 1.0) else float("nan")
