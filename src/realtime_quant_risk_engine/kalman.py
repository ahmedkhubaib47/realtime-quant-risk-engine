"""Dynamic hedge-ratio estimation: Kalman filter versus rolling OLS.

State-space form for the regression y_t = alpha_t + beta_t x_t + e_t,
with a local-linear-trend (integrated random walk) beta:

    state       theta_t = [alpha_t, beta_t, slope_t]'
    transition  alpha_t = alpha_{t-1}
                beta_t  = beta_{t-1} + slope_{t-1}
                slope_t = slope_{t-1} + w_t
    observation y_t = [1, x_t, 0] theta_t + e_t,  e_t ~ N(0, R)

A plain random-walk beta lags a smoothly drifting hedge ratio because
every step's drift has to be re-learned from noisy data; carrying the
slope in the state removes most of that lag. Process-noise variances
can be selected by maximizing the Gaussian innovation log-likelihood
on a training segment (see ``select_process_noise``), which uses only
observable data, never the true beta path.
"""

from __future__ import annotations

import math

import numpy as np

_TRANSITION = np.array([[1.0, 0.0, 0.0],
                        [0.0, 1.0, 1.0],
                        [0.0, 0.0, 1.0]])


class KalmanBetaFilter:
    """Local-linear-trend Kalman filter for a time-varying beta."""

    def __init__(self, process_noise_alpha: float = 1e-12,
                 process_noise_beta: float = 1e-8,
                 process_noise_slope: float = 1e-9,
                 observation_noise: float = 1.6e-7,
                 initial_alpha: float = 0.0, initial_beta: float = 1.0,
                 initial_covariance: float = 1.0) -> None:
        self.state = np.array([initial_alpha, initial_beta, 0.0], dtype=float)
        self.covariance = np.eye(3) * initial_covariance
        self.process_noise = np.diag([process_noise_alpha, process_noise_beta,
                                      process_noise_slope])
        self.observation_noise = observation_noise
        self.count = 0
        self.innovation_loglikelihood = 0.0

    def update(self, x: float, y: float) -> float:
        """Absorb one (market, asset) return pair; return filtered beta."""
        # Predict.
        self.state = _TRANSITION @ self.state
        self.covariance = (_TRANSITION @ self.covariance @ _TRANSITION.T
                           + self.process_noise)
        h = np.array([1.0, x, 0.0])
        innovation = y - h @ self.state
        innovation_var = float(h @ self.covariance @ h + self.observation_noise)
        self.innovation_loglikelihood += -0.5 * (
            math.log(2.0 * math.pi * innovation_var)
            + innovation ** 2 / innovation_var)
        gain = self.covariance @ h / innovation_var
        self.state = self.state + gain * innovation
        # Joseph form keeps the covariance symmetric positive definite.
        a = np.eye(3) - np.outer(gain, h)
        self.covariance = (a @ self.covariance @ a.T
                           + self.observation_noise * np.outer(gain, gain))
        self.count += 1
        return float(self.state[1])

    @property
    def alpha(self) -> float:
        return float(self.state[0])

    @property
    def beta(self) -> float:
        return float(self.state[1])

    @property
    def beta_slope(self) -> float:
        return float(self.state[2])

    @property
    def beta_std_error(self) -> float:
        return float(np.sqrt(max(self.covariance[1, 1], 0.0)))


def kalman_beta_path(market_returns: np.ndarray, asset_returns: np.ndarray,
                     **filter_kwargs) -> np.ndarray:
    """Run the filter over a full sample and return the beta path."""
    filt = KalmanBetaFilter(**filter_kwargs)
    return np.array([filt.update(float(x), float(y))
                     for x, y in zip(market_returns, asset_returns)])


def select_process_noise(market_returns: np.ndarray,
                         asset_returns: np.ndarray,
                         slope_grid: np.ndarray | None = None,
                         **filter_kwargs) -> dict:
    """Pick the slope process-noise variance by innovation likelihood.

    The grid is scored on the data passed in (a training segment in the
    reproduction script); the selected value is then frozen for the
    evaluation segment. Returns the full grid so the choice is auditable.
    """
    if slope_grid is None:
        slope_grid = np.array([1e-11, 3e-11, 1e-10, 3e-10, 1e-9, 3e-9,
                               1e-8, 3e-8, 1e-7])
    scores = []
    for q_slope in slope_grid:
        filt = KalmanBetaFilter(process_noise_slope=float(q_slope),
                                **filter_kwargs)
        for x, y in zip(market_returns, asset_returns):
            filt.update(float(x), float(y))
        scores.append(filt.innovation_loglikelihood)
    best = int(np.argmax(scores))
    return {"selected_slope_noise": float(slope_grid[best]),
            "grid": [float(q) for q in slope_grid],
            "loglikelihoods": [float(s) for s in scores]}


def rolling_ols_beta(market_returns: np.ndarray, asset_returns: np.ndarray,
                     window: int = 250) -> np.ndarray:
    """Rolling-window OLS beta; NaN until the first full window."""
    x = np.asarray(market_returns, dtype=float)
    y = np.asarray(asset_returns, dtype=float)
    if window < 2 or window > x.size:
        raise ValueError("window must lie in [2, len(x)]")
    out = np.full(x.size, np.nan)
    # Cumulative sums give every window's moments in O(n) total.
    cx = np.concatenate([[0.0], np.cumsum(x)])
    cy = np.concatenate([[0.0], np.cumsum(y)])
    cxx = np.concatenate([[0.0], np.cumsum(x * x)])
    cxy = np.concatenate([[0.0], np.cumsum(x * y)])
    sx = cx[window:] - cx[:-window]
    sy = cy[window:] - cy[:-window]
    sxx = cxx[window:] - cxx[:-window]
    sxy = cxy[window:] - cxy[:-window]
    out[window - 1:] = (window * sxy - sx * sy) / (window * sxx - sx ** 2)
    return out


def rmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Root-mean-square error over the non-NaN entries of ``estimate``."""
    est = np.asarray(estimate, dtype=float)
    tru = np.asarray(truth, dtype=float)
    mask = ~np.isnan(est)
    return float(np.sqrt(np.mean((est[mask] - tru[mask]) ** 2)))
