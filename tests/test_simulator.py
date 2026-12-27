import numpy as np
import pytest

from realtime_quant_risk_engine import simulator


def test_seasonality_is_u_shaped():
    u = np.linspace(0.0, 1.0, 101)
    s = simulator.intraday_seasonality(u)
    assert s[0] == pytest.approx(s[-1])
    assert s[0] > s[50]
    assert s[50] == pytest.approx(1.0)


def test_seasonality_rejects_out_of_range():
    with pytest.raises(ValueError):
        simulator.intraday_seasonality(1.2)


def test_ticks_are_seeded_and_reproducible():
    a = simulator.simulate_ticks(500, seed=42)
    b = simulator.simulate_ticks(500, seed=42)
    assert [t.price for t in a] == [t.price for t in b]


def test_tick_quotes_are_consistent():
    ticks = simulator.simulate_ticks(2_000, seed=1)
    assert all(t.bid < t.ask for t in ticks)
    assert all(t.volume >= 1 for t in ticks)
    assert all(t.price > 0 for t in ticks)


def test_open_close_volume_exceeds_midday():
    ticks = simulator.simulate_ticks(20_000, seed=3)
    volumes = np.array([t.volume for t in ticks], dtype=float)
    tenth = len(volumes) // 10
    edges = np.concatenate([volumes[:tenth], volumes[-tenth:]]).mean()
    midday = volumes[4 * tenth:6 * tenth].mean()
    assert edges > 1.3 * midday


def test_order_book_structure():
    book = simulator.generate_order_book(mid=100.0, spread_bps=5.0, levels=10, seed=5)
    assert np.all(np.diff(book.bid_prices) < 0)
    assert np.all(np.diff(book.ask_prices) > 0)
    assert book.best_bid < book.best_ask
    assert book.spread_bps == pytest.approx(5.0, abs=2.0)
    # Depth decays away from the top of book on average.
    assert book.bid_sizes[:3].mean() > book.bid_sizes[-3:].mean()


def test_two_assets_beta_path_is_time_varying():
    data = simulator.simulate_two_assets(6_000, seed=9)
    assert data["true_beta"].max() - data["true_beta"].min() > 0.5
    corr = np.corrcoef(data["market_returns"], data["asset_returns"])[0, 1]
    assert 0.5 < corr < 0.99


def test_clustered_returns_volatility_clusters():
    data = simulator.simulate_clustered_returns(20_000, seed=11)
    squared = data["returns"] ** 2
    autocorr = np.corrcoef(squared[:-1], squared[1:])[0, 1]
    assert autocorr > 0.05
    assert data["returns"].std() == pytest.approx(0.001, rel=0.25)
