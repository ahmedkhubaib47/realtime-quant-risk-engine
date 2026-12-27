import math

import numpy as np
import pytest
from scipy import stats

from realtime_quant_risk_engine import risk, simulator


def test_parametric_var_es_known_values():
    var, es = risk.parametric_var_es(mean=0.0, volatility=0.01, alpha=0.99)
    assert var == pytest.approx(0.01 * stats.norm.ppf(0.99), rel=1e-12)
    assert es == pytest.approx(
        0.01 * stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01, rel=1e-12)
    assert es > var


def test_es_at_least_var_historical():
    rng = np.random.default_rng(7)
    losses = -rng.standard_t(5, 50_000) * 0.01
    var, es = risk.historical_var_es(losses, alpha=0.99)
    assert es >= var > 0


def test_fhs_scales_with_current_volatility():
    rng = np.random.default_rng(8)
    returns = rng.normal(0.0, 0.001, 5_000)
    vols = np.full(5_000, 0.001)
    var1, es1 = risk.filtered_historical_var_es(returns, vols, 0.001)
    var2, es2 = risk.filtered_historical_var_es(returns, vols, 0.002)
    assert var2 == pytest.approx(2 * var1)
    assert es2 == pytest.approx(2 * es1)
    assert es1 >= var1


def test_kupiec_known_values():
    # Exactly the expected exceedance count: LR near zero, high p-value.
    result = risk.kupiec_pof(1_000, 10, alpha=0.99)
    assert result["lr_statistic"] == pytest.approx(0.0, abs=1e-9)
    assert result["p_value"] == pytest.approx(1.0, abs=1e-9)
    assert result["expected_exceedances"] == pytest.approx(10.0)

    # Twice the expected rate must reject at conventional levels.
    result = risk.kupiec_pof(1_000, 20, alpha=0.99)
    expected_lr = -2 * (980 * math.log(0.99) + 20 * math.log(0.01)
                        - 980 * math.log(0.98) - 20 * math.log(0.02))
    assert result["lr_statistic"] == pytest.approx(expected_lr, rel=1e-12)
    assert result["p_value"] < 0.01


def test_kupiec_zero_exceedances():
    result = risk.kupiec_pof(250, 0, alpha=0.99)
    assert result["lr_statistic"] == pytest.approx(-2 * 250 * math.log(0.99))
    assert 0.0 < result["p_value"] < 1.0


def test_backtest_counts_exceedances():
    returns = np.array([-0.03, 0.01, -0.005, -0.02])
    forecasts = np.array([0.02, 0.02, 0.02, 0.02])
    result = risk.var_backtest(returns, forecasts, alpha=0.99)
    assert result["exceedances"] == 1  # only -0.03 breaches; -0.02 ties


def test_risk_engine_scores_before_updating():
    engine = risk.IntradayRiskEngine(alpha=0.99)
    engine.update(0.0)
    forecast = engine.forecast()["parametric_var"]
    outcome = engine.update(-(forecast + 0.001))
    assert outcome["parametric_hit"] is True
    assert engine.parametric_exceedances == 1


def test_fhs_backtest_beats_parametric_on_fat_tails():
    data = simulator.simulate_clustered_returns(20_000, seed=20261227)
    returns = data["returns"]
    engine = risk.IntradayRiskEngine(alpha=0.99)
    parametric_var = np.full(len(returns), np.nan)
    fhs_var = np.full(len(returns), np.nan)
    for i, r in enumerate(returns):
        if i >= 500:
            forecast = engine.forecast()
            parametric_var[i] = forecast["parametric_var"]
            fhs_var[i] = forecast["fhs_var"]
        engine.update(float(r))
    parametric = risk.var_backtest(returns, parametric_var)
    fhs = risk.var_backtest(returns, fhs_var)
    assert abs(fhs["exceedances"] - fhs["expected_exceedances"]) < \
        abs(parametric["exceedances"] - parametric["expected_exceedances"])
