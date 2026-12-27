import numpy as np
import pytest

from realtime_quant_risk_engine import kalman, simulator


def test_kalman_recovers_constant_beta():
    rng = np.random.default_rng(4)
    x = rng.normal(0.0, 0.001, 3_000)
    y = 1.7 * x + rng.normal(0.0, 0.0004, 3_000)
    path = kalman.kalman_beta_path(
        x, y, process_noise_beta=1e-10, process_noise_slope=1e-12)
    assert path[-1] == pytest.approx(1.7, abs=0.05)
    assert kalman.rmse(path[500:], np.full(2_500, 1.7)) < 0.05


def test_kalman_beats_rolling_ols_on_drifting_beta():
    data = simulator.simulate_two_assets(6_000, seed=20261227)
    x, y, truth = data["market_returns"], data["asset_returns"], data["true_beta"]
    selection = kalman.select_process_noise(x[:2_000], y[:2_000])
    kalman_path = kalman.kalman_beta_path(
        x, y, process_noise_slope=selection["selected_slope_noise"])
    kalman_rmse = kalman.rmse(kalman_path[2_000:], truth[2_000:])
    for window in (50, 100, 250, 500):
        ols_path = kalman.rolling_ols_beta(x, y, window=window)
        assert kalman_rmse < kalman.rmse(ols_path[2_000:], truth[2_000:])


def test_rolling_ols_recovers_constant_beta():
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 0.001, 2_000)
    y = -0.8 * x + rng.normal(0.0, 0.0002, 2_000)
    path = kalman.rolling_ols_beta(x, y, window=500)
    assert np.isnan(path[:499]).all()
    assert path[-1] == pytest.approx(-0.8, abs=0.05)


def test_kalman_covariance_stays_positive():
    filt = kalman.KalmanBetaFilter()
    rng = np.random.default_rng(6)
    for _ in range(1_000):
        x = rng.normal(0.0, 0.001)
        filt.update(x, 1.2 * x + rng.normal(0.0, 0.0005))
    assert filt.beta_std_error > 0
    assert filt.covariance[0, 0] > 0
