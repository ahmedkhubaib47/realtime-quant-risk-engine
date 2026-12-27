"""Seeded synthetic market-data simulation.

All series produced here are synthetic. The tick simulator combines
geometric Brownian motion, compound-Poisson-style jumps, and U-shaped
intraday seasonality in both volatility and volume. It is a controlled
test bed for the streaming estimators in this package, not a model
calibrated to any real venue or instrument.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TRADING_SECONDS_PER_DAY = 23_400  # 6.5-hour session
TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class Tick:
    """One synthetic trade print with a contemporaneous quote."""

    timestamp_s: float  # seconds since the open
    price: float
    bid: float
    ask: float
    volume: int

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread_bps(self) -> float:
        return 1e4 * (self.ask - self.bid) / self.mid


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters for the synthetic tick simulator."""

    initial_price: float = 100.0
    annual_drift: float = 0.05
    annual_volatility: float = 0.22
    jump_intensity_per_day: float = 1.0
    jump_volatility: float = 0.008  # std. dev. of log jump size
    base_spread_bps: float = 4.0
    spread_volatility_beta: float = 900.0  # bps of spread per unit tick vol
    mean_tick_volume: float = 350.0
    tick_size: float = 0.01
    seasonality_strength: float = 1.6


def intraday_seasonality(fraction_of_day: np.ndarray | float,
                         strength: float = 1.6) -> np.ndarray:
    """U-shaped intraday multiplier, high at the open and close.

    s(u) = 1 + strength * (2u - 1)^2, so s(0) = s(1) = 1 + strength and
    s(0.5) = 1. The shape is a stylized version of the well-documented
    U pattern in intraday volume and volatility.
    """
    u = np.asarray(fraction_of_day, dtype=float)
    if np.any((u < 0.0) | (u > 1.0)):
        raise ValueError("fraction_of_day must lie in [0, 1]")
    return 1.0 + strength * (2.0 * u - 1.0) ** 2


def simulate_ticks(n_ticks: int, seed: int = 20261227,
                   config: SimulationConfig | None = None) -> list[Tick]:
    """Simulate ``n_ticks`` synthetic trade prints over one session.

    Log returns follow dlog S = (mu - sigma_t^2 / 2) dt + sigma_t dW + dJ,
    where sigma_t carries the intraday seasonality factor and dJ is a
    jump term that fires with probability ``jump_intensity_per_day * dt``
    per tick (dt in days). The quoted spread widens with instantaneous
    volatility and seasonality; trade volume is lognormal with a
    seasonal mean.
    """
    cfg = config or SimulationConfig()
    if n_ticks <= 0:
        raise ValueError("n_ticks must be positive")
    rng = np.random.default_rng(seed)

    dt_seconds = TRADING_SECONDS_PER_DAY / n_ticks
    dt_years = dt_seconds / (TRADING_SECONDS_PER_DAY * TRADING_DAYS_PER_YEAR)
    dt_days = dt_seconds / TRADING_SECONDS_PER_DAY
    fractions = (np.arange(n_ticks) + 0.5) / n_ticks
    seasonal = intraday_seasonality(fractions, cfg.seasonality_strength)

    tick_vol = (cfg.annual_volatility * np.sqrt(dt_years)
                * np.sqrt(seasonal / seasonal.mean()))
    diffusion = rng.standard_normal(n_ticks) * tick_vol
    jump_fires = rng.random(n_ticks) < cfg.jump_intensity_per_day * dt_days
    jumps = jump_fires * rng.normal(0.0, cfg.jump_volatility, n_ticks)
    log_returns = ((cfg.annual_drift - 0.5 * cfg.annual_volatility ** 2)
                   * dt_years + diffusion + jumps)
    prices = cfg.initial_price * np.exp(np.cumsum(log_returns))

    spread_bps = (cfg.base_spread_bps * np.sqrt(seasonal / seasonal.mean())
                  + cfg.spread_volatility_beta * tick_vol)
    half_spread = 0.5 * spread_bps * 1e-4 * prices
    bids = np.floor((prices - half_spread) / cfg.tick_size) * cfg.tick_size
    asks = np.ceil((prices + half_spread) / cfg.tick_size) * cfg.tick_size
    asks = np.maximum(asks, bids + cfg.tick_size)

    volume_mean = cfg.mean_tick_volume * seasonal / seasonal.mean()
    volumes = np.maximum(
        1, np.round(rng.lognormal(np.log(volume_mean) - 0.5 * 0.7 ** 2, 0.7))
    ).astype(int)

    return [
        Tick(timestamp_s=float((i + 0.5) * dt_seconds),
             price=float(prices[i]), bid=float(bids[i]), ask=float(asks[i]),
             volume=int(volumes[i]))
        for i in range(n_ticks)
    ]


@dataclass(frozen=True)
class OrderBookSnapshot:
    """A synthetic limit-order-book snapshot around a mid price."""

    mid: float
    bid_prices: np.ndarray   # descending
    bid_sizes: np.ndarray
    ask_prices: np.ndarray   # ascending
    ask_sizes: np.ndarray

    @property
    def best_bid(self) -> float:
        return float(self.bid_prices[0])

    @property
    def best_ask(self) -> float:
        return float(self.ask_prices[0])

    @property
    def spread_bps(self) -> float:
        return 1e4 * (self.best_ask - self.best_bid) / self.mid


def generate_order_book(mid: float, spread_bps: float, levels: int = 10,
                        seed: int = 7, tick_size: float = 0.01,
                        mean_top_size: float = 800.0,
                        depth_decay: float = 0.82) -> OrderBookSnapshot:
    """Generate a depth snapshot with geometrically decaying level sizes.

    Level prices step outward from the best quote in one-tick increments
    (with occasional gaps); displayed sizes decay by ``depth_decay`` per
    level around a lognormal draw, and a common imbalance factor tilts
    total bid versus ask depth.
    """
    if mid <= 0 or levels <= 0:
        raise ValueError("mid and levels must be positive")
    rng = np.random.default_rng(seed)
    half_spread = max(0.5 * spread_bps * 1e-4 * mid, 0.5 * tick_size)
    best_bid = np.floor((mid - half_spread) / tick_size) * tick_size
    best_ask = best_bid + max(tick_size,
                              np.ceil(2 * half_spread / tick_size) * tick_size)

    bid_gaps = rng.integers(1, 3, levels)
    ask_gaps = rng.integers(1, 3, levels)
    bid_prices = best_bid - np.concatenate([[0], np.cumsum(bid_gaps[1:])]) * tick_size
    ask_prices = best_ask + np.concatenate([[0], np.cumsum(ask_gaps[1:])]) * tick_size

    imbalance = rng.normal(0.0, 0.25)
    decay = depth_decay ** np.arange(levels)
    bid_sizes = np.maximum(1.0, mean_top_size * decay * np.exp(imbalance)
                           * rng.lognormal(0.0, 0.45, levels))
    ask_sizes = np.maximum(1.0, mean_top_size * decay * np.exp(-imbalance)
                           * rng.lognormal(0.0, 0.45, levels))
    return OrderBookSnapshot(mid=float(mid), bid_prices=bid_prices,
                             bid_sizes=np.round(bid_sizes),
                             ask_prices=ask_prices,
                             ask_sizes=np.round(ask_sizes))


def simulate_two_assets(n_obs: int, seed: int = 20261227,
                        market_vol: float = 0.002,
                        idiosyncratic_vol: float = 0.0004) -> dict[str, np.ndarray]:
    """Simulate a market/asset return pair with a time-varying true beta.

    The true beta follows beta_t = 1.0 + 0.45 sin(2 pi t / 2000)
    + 0.25 / (1 + exp(-(t - n/2) / 150)), i.e. a slow cycle plus a smooth
    regime shift at mid-sample. Returns are per-minute log returns.
    Keeping the true beta path makes estimator RMSE directly measurable.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_obs)
    true_beta = (1.0 + 0.45 * np.sin(2.0 * np.pi * t / 2000.0)
                 + 0.25 / (1.0 + np.exp(-(t - n_obs / 2.0) / 150.0)))
    market = rng.normal(0.0, market_vol, n_obs)
    asset = true_beta * market + rng.normal(0.0, idiosyncratic_vol, n_obs)
    return {"market_returns": market, "asset_returns": asset,
            "true_beta": true_beta}


def simulate_clustered_returns(n_obs: int, seed: int = 20261227,
                               omega: float = 2.0e-8, alpha: float = 0.08,
                               beta: float = 0.90,
                               student_t_df: float = 6.0) -> dict[str, np.ndarray]:
    """Simulate GARCH(1,1) minute returns with Student-t innovations.

    Volatility clustering plus fat tails make this a deliberately hard
    test bed for a normal parametric VaR model; filtered historical
    simulation should track the tail more closely. The unconditional
    per-minute volatility is sqrt(omega / (1 - alpha - beta)) = 0.001.
    """
    rng = np.random.default_rng(seed)
    variance = np.empty(n_obs)
    returns = np.empty(n_obs)
    variance[0] = omega / (1.0 - alpha - beta)
    scale = np.sqrt((student_t_df - 2.0) / student_t_df)
    innovations = rng.standard_t(student_t_df, n_obs) * scale
    for i in range(n_obs):
        if i > 0:
            variance[i] = omega + alpha * returns[i - 1] ** 2 + beta * variance[i - 1]
        returns[i] = np.sqrt(variance[i]) * innovations[i]
    return {"returns": returns, "true_volatility": np.sqrt(variance)}
