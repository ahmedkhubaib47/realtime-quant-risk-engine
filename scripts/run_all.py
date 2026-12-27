"""One-command reproduction of every number in the README.

Usage:  python scripts/run_all.py

Writes results/summary.json, CSV tables under results/, and figures
under figures/. All data are seeded synthetic series generated inside
this repository; no market data are downloaded.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from realtime_quant_risk_engine import execution, kalman, risk, simulator  # noqa: E402
from realtime_quant_risk_engine.benchmark import run_benchmark  # noqa: E402
from realtime_quant_risk_engine.microstructure import (  # noqa: E402
    depth_weighted_mid, microprice, order_book_imbalance, walk_the_book)
from realtime_quant_risk_engine.online_stats import (  # noqa: E402
    EWMAVolatility, IncrementalTWAP, IncrementalVWAP, RealizedVolatilityTracker)

SEED = 20261227
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tick_and_book_experiment() -> dict:
    ticks = simulator.simulate_ticks(50_000, seed=SEED)
    vwap, twap = IncrementalVWAP(), IncrementalTWAP()
    ewma = EWMAVolatility(initial_variance=1e-8)
    realized = RealizedVolatilityTracker()
    previous = ticks[0].price
    for tick in ticks:
        log_return = np.log(tick.price / previous)
        previous = tick.price
        vwap.update(tick.price, tick.volume)
        twap.update(tick.mid, tick.timestamp_s)
        ewma.update(float(log_return))
        realized.update(float(log_return))

    book = simulator.generate_order_book(mid=ticks[-1].mid, spread_bps=5.0,
                                         levels=10, seed=SEED)
    walk = walk_the_book(book, "buy", quantity=2_000)
    spreads = np.array([t.spread_bps for t in ticks])
    volumes = np.array([t.volume for t in ticks], dtype=float)
    tenth = len(ticks) // 10
    return {
        "n_ticks": len(ticks),
        "first_price": ticks[0].price,
        "last_price": ticks[-1].price,
        "vwap": vwap.value,
        "twap": twap.value,
        "mean_spread_bps": float(spreads.mean()),
        "open_close_volume_ratio": float(
            np.concatenate([volumes[:tenth], volumes[-tenth:]]).mean()
            / volumes[4 * tenth:6 * tenth].mean()),
        "realized_volatility_session": realized.realized_volatility,
        "bipower_volatility_session": realized.bipower_volatility,
        "jump_share_of_variance": float(
            realized.jump_variation / realized.realized_variance),
        "book_best_bid": book.best_bid,
        "book_best_ask": book.best_ask,
        "book_spread_bps": book.spread_bps,
        "book_microprice": microprice(book),
        "book_depth_weighted_mid": depth_weighted_mid(book),
        "book_imbalance": order_book_imbalance(book),
        "walk_the_book_buy_2000_slippage_bps": walk["slippage_bps"],
    }


def kalman_experiment() -> tuple[dict, dict[str, np.ndarray]]:
    data = simulator.simulate_two_assets(6_000, seed=SEED)
    x, y, truth = data["market_returns"], data["asset_returns"], data["true_beta"]
    # Process noise is selected by innovation likelihood on the first
    # 2,000 observations only, then frozen; RMSE is scored afterwards.
    selection = kalman.select_process_noise(x[:2_000], y[:2_000])
    kalman_path = kalman.kalman_beta_path(
        x, y, process_noise_slope=selection["selected_slope_noise"])
    eval_start = 2_000
    summary = {"selected_slope_process_noise": selection["selected_slope_noise"],
               "selection_grid": selection["grid"],
               "selection_loglikelihoods": selection["loglikelihoods"],
               "evaluation_start": eval_start,
               "kalman_rmse": kalman.rmse(kalman_path[eval_start:],
                                          truth[eval_start:])}
    rows = []
    for window in (50, 100, 250, 500):
        ols_path = kalman.rolling_ols_beta(x, y, window=window)
        summary[f"rolling_ols_{window}_rmse"] = kalman.rmse(
            ols_path[eval_start:], truth[eval_start:])
        if window == 100:
            ols_100 = ols_path
    summary["true_beta_min"] = float(truth.min())
    summary["true_beta_max"] = float(truth.max())
    for i in range(0, len(truth), 10):
        rows.append({"observation": i, "true_beta": truth[i],
                     "kalman_beta": kalman_path[i],
                     "rolling_ols_100_beta": ols_100[i]})
    write_csv(RESULTS / "kalman_beta.csv", rows)
    return summary, {"truth": truth, "kalman": kalman_path, "ols": ols_100}


def risk_experiment() -> tuple[dict, dict[str, np.ndarray]]:
    data = simulator.simulate_clustered_returns(20_000, seed=SEED)
    returns = data["returns"]
    engine = risk.IntradayRiskEngine(alpha=0.99, decay=0.94)
    parametric_var = np.full(len(returns), np.nan)
    fhs_var = np.full(len(returns), np.nan)
    warmup = 500
    for i, r in enumerate(returns):
        forecast = engine.forecast()  # committed before seeing r
        if i >= warmup:
            parametric_var[i] = forecast["parametric_var"]
            fhs_var[i] = forecast["fhs_var"]
        engine.update(float(r))

    summary = {}
    for name, forecasts in (("parametric", parametric_var), ("fhs", fhs_var)):
        result = risk.var_backtest(returns, forecasts, alpha=0.99)
        summary[name] = result
    final = engine.forecast()
    summary["final_volatility"] = final["volatility"]
    summary["final_parametric_var"] = final["parametric_var"]
    summary["final_parametric_es"] = final["parametric_es"]
    summary["final_fhs_var"] = final["fhs_var"]
    summary["final_fhs_es"] = final["fhs_es"]
    summary["n_returns"] = len(returns)
    summary["warmup"] = warmup

    rows = [{"observation": i, "return": returns[i],
             "parametric_var_99": parametric_var[i],
             "fhs_var_99": fhs_var[i],
             "parametric_exceedance": bool(-returns[i] > parametric_var[i])
             if not np.isnan(parametric_var[i]) else "",
             "fhs_exceedance": bool(-returns[i] > fhs_var[i])
             if not np.isnan(fhs_var[i]) else ""}
            for i in range(0, len(returns), 5)]
    write_csv(RESULTS / "var_backtest.csv", rows)
    return summary, {"returns": returns, "parametric_var": parametric_var,
                     "fhs_var": fhs_var}


def execution_experiment() -> tuple[dict, dict]:
    params = execution.AlmgrenChrissParams()
    lambdas = np.array([0.0, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5])
    frontier = execution.efficient_frontier(params, lambdas)
    write_csv(RESULTS / "execution_frontier.csv", frontier)

    # Closed form versus direct numerical minimization.
    cross_checks = {}
    for lam in (1e-7, 1e-6, 1e-5):
        closed = execution.trades_from_trajectory(
            execution.optimal_trajectory(params, lam))
        numeric = execution.numeric_optimal_trades(params, lam)
        cross_checks[f"lambda_{lam:g}"] = {
            "max_abs_trade_difference_shares": float(np.max(np.abs(closed - numeric))),
            "closed_form_objective": execution.objective(params, closed, lam),
            "numeric_objective": execution.objective(params, numeric, lam),
        }

    # Simulated shortfall under common random numbers.
    rng = np.random.default_rng(SEED)
    shocks = rng.standard_normal((4_000, params.intervals))
    schedules = {"twap": execution.twap_trades(params),
                 "vwap": execution.vwap_trades(params)}
    for lam in (1e-7, 1e-6, 1e-5):
        schedules[f"almgren_chriss_lambda_{lam:g}"] = \
            execution.trades_from_trajectory(
                execution.optimal_trajectory(params, lam))
    rows, summary = [], {}
    for name, trades in schedules.items():
        shortfall = execution.simulate_shortfall_bps(params, trades, shocks=shocks)
        expected, variance = execution.expected_cost_and_variance(params, trades)
        notional = params.initial_price * params.shares
        row = {"schedule": name,
               "simulated_mean_shortfall_bps": float(shortfall.mean()),
               "simulated_std_shortfall_bps": float(shortfall.std(ddof=1)),
               "analytic_mean_shortfall_bps": 1e4 * expected / notional,
               "analytic_std_shortfall_bps": 1e4 * np.sqrt(variance) / notional}
        rows.append(row)
        summary[name] = row
    write_csv(RESULTS / "execution_shortfall.csv", rows)
    return {"frontier": frontier, "cross_checks": cross_checks,
            "schedules": summary,
            "params": {k: getattr(params, k) for k in
                       ("shares", "horizon_days", "intervals", "volatility",
                        "eta", "gamma", "epsilon", "initial_price")}}, \
        {"params": params, "frontier": frontier}


def make_figures(kalman_data: dict, risk_data: dict, execution_data: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(kalman_data["truth"], label="True beta (simulation)", lw=1.6)
    ax.plot(kalman_data["kalman"], label="Kalman filter", lw=1.0)
    ax.plot(kalman_data["ols"], label="Rolling OLS (100)", lw=1.0)
    ax.set_xlabel("Observation (minutes)")
    ax.set_ylabel("Beta")
    ax.set_title("Dynamic hedge ratio: Kalman filter vs. rolling OLS (synthetic)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "kalman_beta.svg", dpi=150)
    plt.close(fig)

    returns = risk_data["returns"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(-returns, lw=0.4, color="0.6", label="Realized loss")
    ax.plot(risk_data["parametric_var"], lw=0.9, label="Parametric 99% VaR")
    ax.plot(risk_data["fhs_var"], lw=0.9, label="Filtered historical 99% VaR")
    hits = -returns > risk_data["fhs_var"]
    ax.scatter(np.flatnonzero(hits), -returns[hits], s=8, color="crimson",
               label="FHS exceedance", zorder=3)
    ax.set_xlabel("Observation (minutes)")
    ax.set_ylabel("Loss (log-return units)")
    ax.set_title("Intraday 99% VaR forecasts and exceedances (synthetic)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "var_backtest.svg", dpi=150)
    plt.close(fig)

    params = execution_data["params"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for lam in (0.0, 1e-7, 1e-6, 1e-5):
        trajectory = execution.optimal_trajectory(params, lam)
        axes[0].plot(np.arange(params.intervals + 1) * params.tau,
                     trajectory / params.shares, label=f"lambda={lam:g}")
    axes[0].set_xlabel("Time (days)")
    axes[0].set_ylabel("Fraction of order remaining")
    axes[0].set_title("Almgren-Chriss trajectories")
    axes[0].legend(frameon=False, fontsize=8)
    frontier = execution_data["frontier"]
    axes[1].plot([r["shortfall_std_bps"] for r in frontier],
                 [r["expected_shortfall_bps"] for r in frontier], "o-")
    axes[1].set_xlabel("Shortfall std. dev. (bps)")
    axes[1].set_ylabel("Expected shortfall (bps)")
    axes[1].set_title("Execution efficient frontier")
    fig.tight_layout()
    fig.savefig(FIGURES / "execution.svg", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    summary: dict = {"seed": SEED, "data": "seeded synthetic; no market data"}
    summary["ticks_and_book"] = tick_and_book_experiment()
    summary["kalman"], kalman_data = kalman_experiment()
    summary["risk"], risk_data = risk_experiment()
    summary["execution"], execution_data = execution_experiment()
    summary["benchmark"] = run_benchmark(n_ticks=200_000, seed=SEED)
    make_figures(kalman_data, risk_data, execution_data)

    with (RESULTS / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote {RESULTS / 'summary.json'} and figures under {FIGURES}")


if __name__ == "__main__":
    main()
