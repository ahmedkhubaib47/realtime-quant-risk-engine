import numpy as np
import pytest

from realtime_quant_risk_engine import online_stats as os_


def test_welford_matches_batch():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, 5_000)
    online = os_.OnlineMeanVariance()
    for value in x:
        online.update(float(value))
    assert online.mean == pytest.approx(x.mean(), rel=1e-12)
    assert online.variance == pytest.approx(x.var(ddof=1), rel=1e-9)
    assert online.population_variance == pytest.approx(x.var(ddof=0), rel=1e-9)


def test_incremental_vwap_equals_batch():
    rng = np.random.default_rng(1)
    prices = 100 + rng.normal(0, 1, 1_000)
    volumes = rng.integers(1, 500, 1_000)
    vwap = os_.IncrementalVWAP()
    for price, volume in zip(prices, volumes):
        vwap.update(float(price), float(volume))
    assert vwap.value == pytest.approx(os_.batch_vwap(prices, volumes), rel=1e-12)


def test_twap_of_constant_price_is_that_price():
    twap = os_.IncrementalTWAP()
    for t in (0.0, 3.0, 10.0, 25.0):
        twap.update(42.0, t)
    assert twap.value == pytest.approx(42.0)


def test_twap_weights_by_elapsed_time():
    twap = os_.IncrementalTWAP()
    twap.update(100.0, 0.0)
    twap.update(110.0, 10.0)   # 100 held for 10s
    value = twap.update(110.0, 20.0)  # 110 held for 10s
    assert value == pytest.approx(105.0)


def test_ewma_converges_to_constant_return_magnitude():
    ewma = os_.EWMAVolatility(decay=0.94, initial_variance=0.0)
    for _ in range(2_000):
        ewma.update(0.01)
    assert ewma.volatility == pytest.approx(0.01, rel=1e-6)


def test_bipower_below_realized_variance_under_jumps():
    rng = np.random.default_rng(2)
    returns = rng.normal(0.0, 0.001, 5_000)
    jump_index = rng.choice(5_000, size=25, replace=False)
    returns[jump_index] += rng.normal(0.0, 0.01, 25)
    tracker = os_.RealizedVolatilityTracker()
    for r in returns:
        tracker.update(float(r))
    assert tracker.bipower_variation < tracker.realized_variance
    assert tracker.jump_variation > 0
    assert tracker.realized_variance == pytest.approx(
        os_.batch_realized_variance(returns), rel=1e-12)
    assert tracker.bipower_variation == pytest.approx(
        os_.batch_bipower_variation(returns), rel=1e-12)


def test_bipower_close_to_realized_variance_without_jumps():
    rng = np.random.default_rng(3)
    returns = rng.normal(0.0, 0.001, 20_000)
    ratio = (os_.batch_bipower_variation(returns)
             / os_.batch_realized_variance(returns))
    assert ratio == pytest.approx(1.0, abs=0.08)
