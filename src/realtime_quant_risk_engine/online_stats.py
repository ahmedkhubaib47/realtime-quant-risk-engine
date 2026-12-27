"""O(1)-per-update streaming statistics.

Every estimator here keeps constant state and updates in constant time,
which is the property that matters when the same code has to run inside
a tick-processing loop. Batch equivalents are provided only so tests can
verify that the incremental and batch answers agree.
"""

from __future__ import annotations

import math

import numpy as np


class OnlineMeanVariance:
    """Welford's online mean and variance."""

    def __init__(self) -> None:
        self.count = 0
        self._mean = 0.0
        self._m2 = 0.0

    def update(self, x: float) -> float:
        self.count += 1
        delta = x - self._mean
        self._mean += delta / self.count
        self._m2 += delta * (x - self._mean)
        return self._mean

    @property
    def mean(self) -> float:
        return self._mean

    @property
    def variance(self) -> float:
        """Sample variance (ddof=1); 0.0 before two observations."""
        return self._m2 / (self.count - 1) if self.count > 1 else 0.0

    @property
    def population_variance(self) -> float:
        return self._m2 / self.count if self.count else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)


class IncrementalVWAP:
    """Volume-weighted average price, updated trade by trade."""

    def __init__(self) -> None:
        self.total_volume = 0.0
        self._notional = 0.0
        self.trade_count = 0

    def update(self, price: float, volume: float) -> float:
        if volume < 0:
            raise ValueError("volume must be non-negative")
        self._notional += price * volume
        self.total_volume += volume
        self.trade_count += 1
        return self.value

    @property
    def value(self) -> float:
        return self._notional / self.total_volume if self.total_volume else float("nan")


class IncrementalTWAP:
    """Time-weighted average price over irregularly spaced quotes.

    The previous price is carried forward until the next update, so the
    estimate is the integral of the step function divided by elapsed
    time.
    """

    def __init__(self) -> None:
        self._last_price: float | None = None
        self._last_time: float | None = None
        self._integral = 0.0
        self._elapsed = 0.0

    def update(self, price: float, timestamp_s: float) -> float:
        if self._last_time is not None:
            dt = timestamp_s - self._last_time
            if dt < 0:
                raise ValueError("timestamps must be non-decreasing")
            self._integral += self._last_price * dt
            self._elapsed += dt
        self._last_price = price
        self._last_time = timestamp_s
        return self.value

    @property
    def value(self) -> float:
        if self._elapsed > 0:
            return self._integral / self._elapsed
        return self._last_price if self._last_price is not None else float("nan")


class EWMAVolatility:
    """RiskMetrics-style exponentially weighted volatility forecast.

    sigma2_t = lambda * sigma2_{t-1} + (1 - lambda) * r^2_{t-1}.
    ``update`` returns the one-step-ahead volatility forecast after
    absorbing the new return.
    """

    def __init__(self, decay: float = 0.94, initial_variance: float = 1e-6) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("decay must lie in (0, 1)")
        self.decay = decay
        self.variance = initial_variance
        self.count = 0

    def update(self, log_return: float) -> float:
        self.variance = (self.decay * self.variance
                         + (1.0 - self.decay) * log_return ** 2)
        self.count += 1
        return self.volatility

    @property
    def volatility(self) -> float:
        return math.sqrt(self.variance)


class RealizedVolatilityTracker:
    """Realized variance and jump-robust bipower variation, online.

    RV  = sum r_i^2
    BV  = (pi / 2) * sum |r_i| |r_{i-1}|      (Barndorff-Nielsen & Shephard)
    Jump variation is estimated as max(RV - BV, 0). BV is consistent for
    the continuous (diffusive) part of quadratic variation even when the
    price path contains jumps, while RV captures the total.
    """

    def __init__(self) -> None:
        self.count = 0
        self._realized_variance = 0.0
        self._bipower_sum = 0.0
        self._previous_abs_return: float | None = None

    def update(self, log_return: float) -> float:
        self.count += 1
        self._realized_variance += log_return ** 2
        if self._previous_abs_return is not None:
            self._bipower_sum += abs(log_return) * self._previous_abs_return
        self._previous_abs_return = abs(log_return)
        return self.realized_volatility

    @property
    def realized_variance(self) -> float:
        return self._realized_variance

    @property
    def bipower_variation(self) -> float:
        return 0.5 * math.pi * self._bipower_sum

    @property
    def jump_variation(self) -> float:
        return max(self._realized_variance - self.bipower_variation, 0.0)

    @property
    def realized_volatility(self) -> float:
        return math.sqrt(self._realized_variance)

    @property
    def bipower_volatility(self) -> float:
        return math.sqrt(self.bipower_variation)


def batch_vwap(prices: np.ndarray, volumes: np.ndarray) -> float:
    return float(np.average(prices, weights=volumes))


def batch_realized_variance(log_returns: np.ndarray) -> float:
    return float(np.sum(np.asarray(log_returns, dtype=float) ** 2))


def batch_bipower_variation(log_returns: np.ndarray) -> float:
    r = np.abs(np.asarray(log_returns, dtype=float))
    return float(0.5 * np.pi * np.sum(r[1:] * r[:-1]))
