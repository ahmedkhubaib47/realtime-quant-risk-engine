"""Intraday Value-at-Risk / Expected Shortfall and VaR backtesting.

Losses are reported as positive numbers: for a long position with log
return r, the loss is -r. VaR_alpha is the alpha quantile of the loss
distribution and ES_alpha the mean loss conditional on exceeding it.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy import stats

from .online_stats import EWMAVolatility


def parametric_var_es(mean: float, volatility: float,
                      alpha: float = 0.99) -> tuple[float, float]:
    """Normal (delta-normal) VaR and ES for a long position.

    VaR = -(mu + sigma * z_{1-alpha});  ES = -mu + sigma * phi(z_alpha)
    / (1 - alpha), where z_alpha is the alpha standard-normal quantile.
    """
    if volatility < 0 or not 0.0 < alpha < 1.0:
        raise ValueError("volatility >= 0 and alpha in (0, 1) required")
    z = stats.norm.ppf(alpha)
    var = -(mean - volatility * z)
    es = -mean + volatility * stats.norm.pdf(z) / (1.0 - alpha)
    return float(var), float(es)


def historical_var_es(losses: np.ndarray,
                      alpha: float = 0.99) -> tuple[float, float]:
    """Empirical VaR and ES from a loss sample."""
    losses = np.asarray(losses, dtype=float)
    if losses.size == 0:
        raise ValueError("empty loss sample")
    # Linear-interpolation quantile via partition: O(n), no full sort,
    # which keeps this usable inside a tick loop.
    position = alpha * (losses.size - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, losses.size - 1)
    partitioned = np.partition(losses, [lower, upper]) if upper > lower \
        else np.partition(losses, lower)
    var = float(partitioned[lower]
                + (position - lower) * (partitioned[upper] - partitioned[lower]))
    tail = losses[losses >= var]
    return var, float(tail.mean())


def filtered_historical_var_es(returns: np.ndarray,
                               volatility_forecasts: np.ndarray,
                               current_volatility: float,
                               alpha: float = 0.99) -> tuple[float, float]:
    """Filtered historical simulation (Barone-Adesi, Giannopoulos &
    Vosper 1999).

    Historical returns are standardized by the volatility forecast that
    was live at the time, then rescaled by the current volatility
    forecast. This keeps the empirical tail shape while letting the
    risk level move with current conditions.
    """
    returns = np.asarray(returns, dtype=float)
    vols = np.asarray(volatility_forecasts, dtype=float)
    if returns.shape != vols.shape or np.any(vols <= 0):
        raise ValueError("returns and positive volatility forecasts must align")
    standardized_losses = -returns / vols
    var_std, es_std = historical_var_es(standardized_losses, alpha)
    return var_std * current_volatility, es_std * current_volatility


class IntradayRiskEngine:
    """Streaming one-step-ahead VaR/ES with two competing models.

    Each ``update`` first scores the incoming return against the VaR
    forecast made before seeing it (that is what makes the exceedance
    count a genuine out-of-sample backtest), then absorbs the return
    into the EWMA volatility and the filtered-historical-simulation
    window.
    """

    def __init__(self, alpha: float = 0.99, decay: float = 0.94,
                 fhs_window: int = 2_000, fhs_refresh_interval: int = 25,
                 initial_variance: float = 1e-6) -> None:
        # The FHS tail quantile is refreshed every ``fhs_refresh_interval``
        # updates (and rescaled by current volatility in between), the
        # same periodic-refresh pattern production risk engines use to
        # keep per-tick latency bounded.
        self.alpha = alpha
        self.ewma = EWMAVolatility(decay=decay, initial_variance=initial_variance)
        self._standardized_losses: deque[float] = deque(maxlen=fhs_window)
        self.count = 0
        self.parametric_exceedances = 0
        self.fhs_exceedances = 0
        # Normal quantile constants are cached once; recomputing them
        # per tick would dominate the streaming latency budget.
        z = stats.norm.ppf(alpha)
        self._var_factor = float(z)
        self._es_factor = float(stats.norm.pdf(z) / (1.0 - alpha))
        self._parametric_var = self._var_factor * self.ewma.volatility
        self._parametric_es = self._es_factor * self.ewma.volatility
        self._fhs_var = self._fhs_es = float("nan")
        self._fhs_var_std = self._fhs_es_std = float("nan")
        self.fhs_refresh_interval = fhs_refresh_interval

    def forecast(self) -> dict[str, float]:
        return {"volatility": self.ewma.volatility,
                "parametric_var": self._parametric_var,
                "parametric_es": self._parametric_es,
                "fhs_var": self._fhs_var,
                "fhs_es": self._fhs_es}

    def update(self, log_return: float) -> dict[str, float]:
        loss = -log_return
        scored = self.count > 0
        parametric_hit = bool(scored and loss > self._parametric_var)
        fhs_hit = bool(scored and not math.isnan(self._fhs_var)
                       and loss > self._fhs_var)
        self.parametric_exceedances += parametric_hit
        self.fhs_exceedances += fhs_hit

        vol_before = self.ewma.volatility
        if vol_before > 0:
            self._standardized_losses.append(loss / vol_before)
        self.ewma.update(log_return)
        self.count += 1

        self._parametric_var = self._var_factor * self.ewma.volatility
        self._parametric_es = self._es_factor * self.ewma.volatility
        if len(self._standardized_losses) >= 100:
            if self.count % self.fhs_refresh_interval == 0 or math.isnan(self._fhs_var_std):
                self._fhs_var_std, self._fhs_es_std = historical_var_es(
                    np.fromiter(self._standardized_losses, dtype=float),
                    self.alpha)
            self._fhs_var = self._fhs_var_std * self.ewma.volatility
            self._fhs_es = self._fhs_es_std * self.ewma.volatility
        return {**self.forecast(), "loss": loss,
                "parametric_hit": parametric_hit, "fhs_hit": fhs_hit}


def kupiec_pof(n_obs: int, exceedances: int,
               alpha: float = 0.99) -> dict[str, float]:
    """Kupiec (1995) proportion-of-failures likelihood-ratio test.

    H0: the exceedance probability equals p = 1 - alpha. The statistic
    LR = -2 log[ (1-p)^(n-x) p^x / (1-x/n)^(n-x) (x/n)^x ] is
    asymptotically chi-square with one degree of freedom.
    """
    if n_obs <= 0 or not 0 <= exceedances <= n_obs:
        raise ValueError("require 0 <= exceedances <= n_obs and n_obs > 0")
    p = 1.0 - alpha
    x, n = exceedances, n_obs
    if x == 0:
        lr = -2.0 * n * math.log(1.0 - p)
    elif x == n:
        lr = -2.0 * n * math.log(p)
    else:
        log_likelihood_null = (n - x) * math.log(1.0 - p) + x * math.log(p)
        log_likelihood_alt = (n - x) * math.log(1.0 - x / n) + x * math.log(x / n)
        lr = -2.0 * (log_likelihood_null - log_likelihood_alt)
    return {"n_obs": n, "exceedances": x, "expected_exceedances": n * p,
            "exceedance_rate": x / n, "lr_statistic": float(lr),
            "p_value": float(stats.chi2.sf(lr, df=1))}


def var_backtest(returns: np.ndarray, var_forecasts: np.ndarray,
                 alpha: float = 0.99) -> dict[str, float]:
    """Count exceedances of pre-committed VaR forecasts and run Kupiec."""
    returns = np.asarray(returns, dtype=float)
    forecasts = np.asarray(var_forecasts, dtype=float)
    if returns.shape != forecasts.shape:
        raise ValueError("returns and var_forecasts must align")
    mask = ~np.isnan(forecasts)
    exceedances = int(np.sum(-returns[mask] > forecasts[mask]))
    return kupiec_pof(int(mask.sum()), exceedances, alpha)
