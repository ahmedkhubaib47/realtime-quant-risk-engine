"""End-to-end tick-processing latency and throughput benchmark.

Each synthetic tick is pushed through the full streaming stack: online
mean/variance of log returns, incremental VWAP/TWAP, EWMA volatility,
realized/bipower variation, a Kalman beta update against a synthetic
market return, and the intraday VaR engine. Per-tick latency is timed
with ``time.perf_counter_ns`` around the processing step only; tick
generation happens before timing starts. Numbers are machine-dependent
and are reported with that caveat wherever they appear.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .kalman import KalmanBetaFilter
from .online_stats import (EWMAVolatility, IncrementalTWAP, IncrementalVWAP,
                           OnlineMeanVariance, RealizedVolatilityTracker)
from .risk import IntradayRiskEngine
from .simulator import simulate_ticks


def run_benchmark(n_ticks: int = 200_000, seed: int = 20261227) -> dict:
    ticks = simulate_ticks(n_ticks, seed=seed)
    rng = np.random.default_rng(seed + 1)
    # Synthetic market return correlated with the tick series, so the
    # Kalman hedge ratio in the loop estimates a meaningful beta (~1.2).
    tick_prices = np.array([t.price for t in ticks])
    tick_returns = np.concatenate([[0.0], np.diff(np.log(tick_prices))])
    market_returns = tick_returns / 1.2 + rng.normal(
        0.0, 0.3 * tick_returns.std(), n_ticks)

    stats = OnlineMeanVariance()
    vwap = IncrementalVWAP()
    twap = IncrementalTWAP()
    ewma = EWMAVolatility(initial_variance=1e-8)
    realized = RealizedVolatilityTracker()
    kalman = KalmanBetaFilter(observation_noise=1e-8)
    risk_engine = IntradayRiskEngine(initial_variance=1e-8)

    latencies_ns = np.empty(n_ticks, dtype=np.int64)
    previous_price = ticks[0].price
    wall_start = time.perf_counter()
    for i, tick in enumerate(ticks):
        start = time.perf_counter_ns()
        log_return = math.log(tick.price / previous_price)
        previous_price = tick.price
        stats.update(log_return)
        vwap.update(tick.price, tick.volume)
        twap.update(tick.mid, tick.timestamp_s)
        ewma.update(log_return)
        realized.update(log_return)
        kalman.update(float(market_returns[i]), log_return)
        risk_engine.update(log_return)
        latencies_ns[i] = time.perf_counter_ns() - start
    wall_seconds = time.perf_counter() - wall_start

    latency_us = latencies_ns / 1e3
    return {
        "n_ticks": n_ticks,
        "wall_seconds": wall_seconds,
        "ticks_per_second": n_ticks / wall_seconds,
        "latency_us_p50": float(np.percentile(latency_us, 50)),
        "latency_us_p95": float(np.percentile(latency_us, 95)),
        "latency_us_p99": float(np.percentile(latency_us, 99)),
        "latency_us_mean": float(latency_us.mean()),
        "final_vwap": vwap.value,
        "final_twap": twap.value,
        "final_ewma_volatility": ewma.volatility,
        "realized_volatility": realized.realized_volatility,
        "bipower_volatility": realized.bipower_volatility,
        "final_kalman_beta": kalman.beta,
    }
