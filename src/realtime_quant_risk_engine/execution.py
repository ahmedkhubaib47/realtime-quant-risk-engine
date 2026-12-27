"""Almgren-Chriss optimal execution.

A trader must sell X shares over horizon T in N intervals of length
tau = T / N. With permanent impact gamma, temporary impact eta, fixed
per-share cost epsilon, and price volatility sigma (dollars per share
per sqrt(time)), the implementation shortfall of a trade list
n_1..n_N has, following Almgren & Chriss (2001),

    E[cost] = epsilon * X + (gamma / 2) * X^2
              + eta_hat * sum_j n_j^2 / tau ,   eta_hat = eta - gamma tau / 2
    Var     = sigma^2 * tau * sum_j x_j^2       (x_j = shares remaining)

Minimizing E + lambda * Var gives the closed-form trajectory

    x_j = X * sinh(kappa (T - t_j)) / sinh(kappa T),
    kappa = sqrt(lambda sigma^2 / eta_hat).

The closed form is cross-checked against direct numerical minimization
of the same objective, and schedules are compared by simulated
implementation shortfall under common random numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .simulator import intraday_seasonality


@dataclass(frozen=True)
class AlmgrenChrissParams:
    shares: float = 1_000_000.0
    horizon_days: float = 1.0
    intervals: int = 78              # 5-minute intervals in a 6.5h session
    volatility: float = 1.0          # dollars per share per sqrt(day)
    eta: float = 5.0e-8              # temporary impact coefficient
    gamma: float = 2.5e-8            # permanent impact coefficient
    epsilon: float = 0.01            # fixed cost per share (half spread)
    initial_price: float = 50.0

    @property
    def tau(self) -> float:
        return self.horizon_days / self.intervals

    @property
    def eta_hat(self) -> float:
        return self.eta - 0.5 * self.gamma * self.tau


def kappa(params: AlmgrenChrissParams, risk_aversion: float) -> float:
    if risk_aversion < 0:
        raise ValueError("risk_aversion must be non-negative")
    return float(np.sqrt(risk_aversion * params.volatility ** 2 / params.eta_hat))


def optimal_trajectory(params: AlmgrenChrissParams,
                       risk_aversion: float) -> np.ndarray:
    """Shares remaining x_0..x_N under the closed-form optimum."""
    j = np.arange(params.intervals + 1)
    k = kappa(params, risk_aversion)
    if k * params.horizon_days < 1e-8:  # risk-neutral limit is TWAP
        return params.shares * (1.0 - j / params.intervals)
    return (params.shares
            * np.sinh(k * (params.horizon_days - j * params.tau))
            / np.sinh(k * params.horizon_days))


def trades_from_trajectory(trajectory: np.ndarray) -> np.ndarray:
    return -np.diff(trajectory)


def expected_cost_and_variance(params: AlmgrenChrissParams,
                               trades: np.ndarray) -> tuple[float, float]:
    """Analytic E[shortfall] (dollars) and Var[shortfall] (dollars^2)."""
    trades = np.asarray(trades, dtype=float)
    remaining = params.shares - np.cumsum(trades)  # x_1..x_N (x_N = 0)
    expected = (params.epsilon * params.shares
                + 0.5 * params.gamma * params.shares ** 2
                + params.eta_hat * float(np.sum(trades ** 2)) / params.tau)
    variance = params.volatility ** 2 * params.tau * float(np.sum(remaining ** 2))
    return float(expected), float(variance)


def objective(params: AlmgrenChrissParams, trades: np.ndarray,
              risk_aversion: float) -> float:
    expected, variance = expected_cost_and_variance(params, trades)
    return expected + risk_aversion * variance


def numeric_optimal_trades(params: AlmgrenChrissParams,
                           risk_aversion: float) -> np.ndarray:
    """Minimize E + lambda Var numerically (SLSQP, sum of trades = X).

    Exists to cross-validate the closed form; the two must agree to
    optimizer tolerance.
    """
    n = params.intervals
    # Optimize over fractions of the order, with the objective scaled to
    # units of $100k, so SLSQP tolerances are meaningful at this size.
    def scaled_objective(fractions: np.ndarray) -> float:
        return objective(params, fractions * params.shares, risk_aversion) / 1e5

    def scaled_gradient(fractions: np.ndarray) -> np.ndarray:
        trades = fractions * params.shares
        remaining = params.shares - np.cumsum(trades)
        grad = 2.0 * params.eta_hat * trades / params.tau
        suffix = np.cumsum(remaining[::-1])[::-1]  # sum_{k>=j} x_k
        grad -= 2.0 * risk_aversion * params.volatility ** 2 * params.tau * suffix
        return grad * params.shares / 1e5

    result = minimize(
        scaled_objective, np.full(n, 1.0 / n), jac=scaled_gradient,
        method="SLSQP",
        bounds=[(0.0, None)] * n,
        constraints=[{"type": "eq", "fun": lambda u: u.sum() - 1.0,
                      "jac": lambda u: np.ones(n)}],
        options={"maxiter": 500, "ftol": 1e-14},
    )
    if not result.success:
        raise RuntimeError(f"numeric optimization failed: {result.message}")
    return result.x * params.shares


def twap_trades(params: AlmgrenChrissParams) -> np.ndarray:
    return np.full(params.intervals, params.shares / params.intervals)


def vwap_trades(params: AlmgrenChrissParams,
                seasonality_strength: float = 1.6) -> np.ndarray:
    """Trades proportional to the expected U-shaped volume profile."""
    fractions = (np.arange(params.intervals) + 0.5) / params.intervals
    weights = intraday_seasonality(fractions, seasonality_strength)
    return params.shares * weights / weights.sum()


def simulate_shortfall_bps(params: AlmgrenChrissParams, trades: np.ndarray,
                           n_paths: int = 2_000, seed: int = 20261227,
                           shocks: np.ndarray | None = None) -> np.ndarray:
    """Simulated implementation shortfall in bps of arrival notional.

    The unaffected price follows arithmetic Brownian motion; each trade
    executes at the interval price less permanent impact already caused,
    less temporary impact eta * n_j / tau, less epsilon. Passing shared
    ``shocks`` gives common random numbers across schedules.
    """
    trades = np.asarray(trades, dtype=float)
    if shocks is None:
        rng = np.random.default_rng(seed)
        shocks = rng.standard_normal((n_paths, params.intervals))
    increments = params.volatility * np.sqrt(params.tau) * shocks
    # Price at the start of each interval (arrival price for interval 1).
    interval_prices = params.initial_price + np.concatenate(
        [np.zeros((shocks.shape[0], 1)), np.cumsum(increments[:, :-1], axis=1)],
        axis=1)
    sold_before = np.concatenate([[0.0], np.cumsum(trades)[:-1]])
    execution_prices = (interval_prices
                        - params.gamma * (sold_before + 0.5 * trades)
                        - params.eta * trades / params.tau
                        - params.epsilon)
    proceeds = execution_prices @ trades
    arrival_notional = params.initial_price * params.shares
    return 1e4 * (arrival_notional - proceeds) / arrival_notional


def efficient_frontier(params: AlmgrenChrissParams,
                       risk_aversions: np.ndarray) -> list[dict[str, float]]:
    """Analytic (E, std) of shortfall along the optimal frontier."""
    rows = []
    for lam in risk_aversions:
        trades = trades_from_trajectory(optimal_trajectory(params, float(lam)))
        expected, variance = expected_cost_and_variance(params, trades)
        notional = params.initial_price * params.shares
        rows.append({
            "risk_aversion": float(lam),
            "kappa_per_day": kappa(params, float(lam)),
            "expected_shortfall_bps": 1e4 * expected / notional,
            "shortfall_std_bps": 1e4 * np.sqrt(variance) / notional,
            "first_interval_pct": 100.0 * trades[0] / params.shares,
        })
    return rows
