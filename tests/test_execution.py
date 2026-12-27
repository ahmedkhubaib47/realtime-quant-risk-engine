import numpy as np
import pytest

from realtime_quant_risk_engine import execution

PARAMS = execution.AlmgrenChrissParams()


@pytest.mark.parametrize("lam", [0.0, 1e-7, 1e-6, 1e-5, 1e-4])
def test_trajectory_endpoints_and_trade_sum(lam):
    trajectory = execution.optimal_trajectory(PARAMS, lam)
    trades = execution.trades_from_trajectory(trajectory)
    assert trajectory[0] == pytest.approx(PARAMS.shares)
    assert trajectory[-1] == pytest.approx(0.0, abs=1e-6)
    assert trades.sum() == pytest.approx(PARAMS.shares, rel=1e-12)
    assert np.all(trades >= 0)
    assert np.all(np.diff(trajectory) <= 0)


def test_risk_neutral_limit_is_twap():
    trajectory = execution.optimal_trajectory(PARAMS, 0.0)
    trades = execution.trades_from_trajectory(trajectory)
    assert trades == pytest.approx(execution.twap_trades(PARAMS))


def test_higher_risk_aversion_front_loads():
    first_trades = [
        execution.trades_from_trajectory(
            execution.optimal_trajectory(PARAMS, lam))[0]
        for lam in (1e-7, 1e-6, 1e-5)
    ]
    assert first_trades[0] < first_trades[1] < first_trades[2]


def test_closed_form_matches_numeric_optimization():
    for lam in (1e-7, 1e-6, 1e-5):
        closed = execution.trades_from_trajectory(
            execution.optimal_trajectory(PARAMS, lam))
        numeric = execution.numeric_optimal_trades(PARAMS, lam)
        assert np.max(np.abs(closed - numeric)) < 0.0005 * PARAMS.shares
        assert execution.objective(PARAMS, closed, lam) == pytest.approx(
            execution.objective(PARAMS, numeric, lam), rel=1e-5)


def test_frontier_trades_expected_cost_for_variance():
    frontier = execution.efficient_frontier(
        PARAMS, np.array([0.0, 1e-7, 1e-6, 1e-5]))
    expected = [row["expected_shortfall_bps"] for row in frontier]
    std = [row["shortfall_std_bps"] for row in frontier]
    assert expected == sorted(expected)          # paying more on average
    assert std == sorted(std, reverse=True)      # for less uncertainty


def test_vwap_schedule_is_u_shaped_and_complete():
    trades = execution.vwap_trades(PARAMS)
    assert trades.sum() == pytest.approx(PARAMS.shares)
    assert trades[0] > trades[len(trades) // 2]
    assert trades[-1] > trades[len(trades) // 2]


def test_simulated_shortfall_matches_analytic_moments():
    trades = execution.trades_from_trajectory(
        execution.optimal_trajectory(PARAMS, 1e-6))
    shortfall = execution.simulate_shortfall_bps(
        PARAMS, trades, n_paths=20_000, seed=13)
    expected, variance = execution.expected_cost_and_variance(PARAMS, trades)
    notional = PARAMS.initial_price * PARAMS.shares
    analytic_mean = 1e4 * expected / notional
    analytic_std = 1e4 * np.sqrt(variance) / notional
    assert shortfall.mean() == pytest.approx(analytic_mean, abs=3.0)
    assert shortfall.std(ddof=1) == pytest.approx(analytic_std, rel=0.05)


def test_ac_reduces_shortfall_variance_vs_twap():
    rng = np.random.default_rng(14)
    shocks = rng.standard_normal((4_000, PARAMS.intervals))
    twap = execution.simulate_shortfall_bps(
        PARAMS, execution.twap_trades(PARAMS), shocks=shocks)
    ac_trades = execution.trades_from_trajectory(
        execution.optimal_trajectory(PARAMS, 1e-6))
    ac = execution.simulate_shortfall_bps(PARAMS, ac_trades, shocks=shocks)
    assert ac.std(ddof=1) < twap.std(ddof=1)
    assert ac.mean() > twap.mean()  # variance reduction is not free
