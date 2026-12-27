import numpy as np
import pytest

from realtime_quant_risk_engine import microstructure, simulator
from realtime_quant_risk_engine.benchmark import run_benchmark


@pytest.fixture(scope="module")
def book():
    return simulator.generate_order_book(mid=100.0, spread_bps=6.0, levels=10, seed=21)


def test_microprice_inside_spread(book):
    assert book.best_bid <= microstructure.microprice(book) <= book.best_ask


def test_imbalance_bounds(book):
    imbalance = microstructure.order_book_imbalance(book)
    assert -1.0 <= imbalance <= 1.0
    top = microstructure.order_book_imbalance(book, levels=1)
    assert -1.0 <= top <= 1.0


def test_walk_the_book_cost_increases_with_size(book):
    small = microstructure.walk_the_book(book, "buy", 100)
    large = microstructure.walk_the_book(book, "buy", 3_000)
    assert large["slippage_bps"] > small["slippage_bps"] > 0
    sell = microstructure.walk_the_book(book, "sell", 100)
    assert sell["slippage_bps"] > 0
    with pytest.raises(ValueError):
        microstructure.walk_the_book(book, "buy", 10 ** 9)


def test_effective_spread_sign():
    assert microstructure.effective_spread_bps(100.05, 100.0, "buy") == \
        pytest.approx(10.0)
    assert microstructure.effective_spread_bps(99.95, 100.0, "sell") == \
        pytest.approx(10.0)


def test_kyle_lambda_recovers_impact():
    rng = np.random.default_rng(22)
    signed_volume = rng.normal(0.0, 1_000.0, 5_000)
    price_changes = 2e-6 * signed_volume + rng.normal(0.0, 0.001, 5_000)
    assert microstructure.kyle_lambda(price_changes, signed_volume) == \
        pytest.approx(2e-6, rel=0.1)


def test_benchmark_reports_latency_percentiles():
    result = run_benchmark(n_ticks=20_000, seed=23)
    assert result["ticks_per_second"] > 0
    assert 0 < result["latency_us_p50"] <= result["latency_us_p95"] \
        <= result["latency_us_p99"]
    assert result["final_vwap"] > 0
