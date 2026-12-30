# Real-Time Quantitative Risk Engine

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS.

A streaming quantitative risk engine in Python: a seeded synthetic tick
and order-book simulator feeds O(1)-per-tick estimators (incremental
VWAP/TWAP, EWMA volatility, realized and bipower variation), a Kalman
filter dynamic hedge ratio benchmarked against rolling OLS, intraday
Value-at-Risk / Expected Shortfall with a Kupiec backtest, and
Almgren–Chriss optimal execution cross-validated against numerical
optimization — with an end-to-end latency benchmark of the full stack.

## Abstract

Most textbook risk estimators are batch procedures; a trading or risk
desk needs the same quantities updated tick by tick, with bounded
latency and no look-ahead. This project implements that streaming layer
end to end and validates each component against something checkable:
incremental statistics against their batch equivalents, the Kalman
hedge ratio against the known true beta path of the simulation, VaR
forecasts against out-of-sample exceedances scored before each return
is absorbed, and the Almgren–Chriss closed-form trajectory against
direct numerical minimization of the same objective. On seeded
synthetic data, the Kalman filter tracks a drifting beta with RMSE
0.0284 versus 0.0507 for 100-observation rolling OLS; filtered
historical simulation produces 205 exceedances against 195 expected at
the 99% level (Kupiec p = 0.48) where a normal parametric model
produces 361 (p ≈ 10⁻²⁶); and the full per-tick stack processes about
26,000 ticks per second in CPython (median per-tick latency 32.8 µs on
the development machine). All data are synthetic and labeled as such;
no market data are used anywhere in this repository.

## Contribution

- **Streaming-first design.** Every estimator keeps constant state and
  updates in O(1): Welford mean/variance, incremental VWAP and
  time-weighted TWAP, RiskMetrics EWMA volatility, and realized /
  bipower variation with an online jump-variation decomposition.
- **Honest estimator comparison.** The simulation keeps the true
  time-varying beta, so hedge-ratio RMSE is measured, not asserted.
  Kalman process noise is selected by innovation log-likelihood on a
  training segment only — never by peeking at the true beta — and
  scored on a later segment against four rolling-OLS windows.
- **Backtest discipline.** The VaR engine scores each return against
  the forecast committed before seeing it, then updates. The
  parametric-versus-FHS contrast on fat-tailed, volatility-clustered
  returns is reported with Kupiec proportion-of-failures tests,
  including the parametric model's decisive rejection.
- **Execution with a cross-check.** Almgren–Chriss trajectories are
  verified against SLSQP minimization of the identical objective, and
  simulated implementation shortfall (common random numbers across
  schedules) is checked against the analytic mean and variance.
- **Measured latency.** Per-tick latency percentiles are timed with
  `time.perf_counter_ns` around the full processing stack, not quoted
  from asymptotics. Two production-style optimizations are documented
  in code: cached normal-quantile constants and periodic refresh of
  the FHS tail quantile.

## Provenance

New independent project, December 2026. All series are seeded synthetic
data generated inside this repository (`seed = 20261227` for headline
results): geometric Brownian motion with jumps and U-shaped intraday
seasonality for ticks, a GARCH(1,1) Student-t process for the VaR
backtest, and a known drifting-beta factor model for the hedge-ratio
study. No market, employer, client, or third-party data are used, and
no paid APIs or services are required. Results below come from running
`scripts/run_all.py` on 2026-12-27 and are stored in
[`results/summary.json`](results/summary.json).

## Methods

### Tick and order-book simulation (`simulator.py`, `microstructure.py`)

Log returns follow d log S = (μ − σ²ₜ/2) dt + σₜ dW + dJ over a
6.5-hour session, with σₜ scaled by the U-shaped seasonality factor
s(u) = 1 + 1.6(2u − 1)² (u = fraction of the session), jumps arriving
as a Poisson process (intensity 1.0/day, log-jump std. dev. 0.008), a
quoted spread that widens with instantaneous volatility and
seasonality, and lognormal trade volume with a seasonal mean. Order
books carry 10 levels per side with geometrically decaying displayed
sizes and a common imbalance tilt. Microstructure measures include the
top-of-book microprice, depth-weighted mid, order-book imbalance,
walk-the-book slippage, effective spread, and Kyle's lambda.

### Online statistics (`online_stats.py`)

- EWMA variance: σ²ₜ = λσ²ₜ₋₁ + (1 − λ) r²ₜ₋₁, λ = 0.94.
- Realized variance RV = Σ r²ᵢ and bipower variation
  BV = (π/2) Σ |rᵢ| |rᵢ₋₁| (Barndorff-Nielsen & Shephard), with jump
  variation estimated as max(RV − BV, 0). BV estimates the continuous
  part of quadratic variation even when the path jumps.

### Dynamic hedge ratio (`kalman.py`)

For yₜ = αₜ + βₜ xₜ + eₜ the state is [αₜ, βₜ, slopeₜ] with a
local-linear-trend (integrated random walk) beta:
βₜ = βₜ₋₁ + slopeₜ₋₁, slopeₜ = slopeₜ₋₁ + wₜ. Carrying the slope
removes most of the lag a plain random-walk beta shows on a smoothly
drifting hedge ratio. The slope process-noise variance is chosen from
a grid by Gaussian innovation log-likelihood on the first 2,000
observations, then frozen. Rolling OLS is computed in O(n) for all
windows from cumulative sums.

### Intraday VaR/ES and backtesting (`risk.py`)

Losses are positive numbers (loss = −return for a long position).
Two one-step-ahead 99% models compete on 20,000 simulated GARCH(1,1)
minute returns with Student-t(6) innovations (unconditional volatility
0.10% per minute):

- **Parametric (delta-normal):** VaR = σ z₀.₉₉,
  ES = σ φ(z₀.₉₉) / 0.01, with σ the EWMA forecast.
- **Filtered historical simulation** (Barone-Adesi, Giannopoulos &
  Vosper): historical returns are standardized by the volatility
  forecast live at the time, the empirical 99% tail is taken, and the
  result is rescaled by current volatility. The standardized tail is
  refreshed every 25 updates and rescaled in between.

Exceedances are scored out of sample after a 500-observation warm-up
(19,500 scored forecasts) and tested with Kupiec's
proportion-of-failures likelihood-ratio statistic, asymptotically
χ²₁ under correct coverage.

### Optimal execution (`execution.py`)

Selling X = 1,000,000 shares at $50 over one day in N = 78 five-minute
intervals, with volatility σ = $1.00/share/√day, temporary impact
η = 5×10⁻⁸, permanent impact γ = 2.5×10⁻⁸, and fixed cost
ε = $0.01/share. For a trade list n₁…n_N (Almgren & Chriss 2001):

- E[shortfall] = εX + (γ/2)X² + η̂ Σ n²ⱼ/τ, η̂ = η − γτ/2
- Var[shortfall] = σ²τ Σ x²ⱼ (xⱼ = shares remaining)

Minimizing E + λ·Var gives xⱼ = X sinh(κ(T − tⱼ)) / sinh(κT) with
κ = √(λσ²/η̂). The closed form is cross-checked against SLSQP
minimization over trade fractions with an analytic gradient, and
implementation shortfall is simulated on 4,000 arithmetic-Brownian
price paths with common random numbers across TWAP, VWAP
(volume-profile), and Almgren–Chriss schedules.

### Latency benchmark (`benchmark.py`)

Each of 200,000 synthetic ticks is pushed through online mean/variance,
VWAP, TWAP, EWMA volatility, realized/bipower variation, a Kalman
beta update, and the VaR engine. Per-tick latency is measured with
`time.perf_counter_ns` around processing only (tick generation is
excluded). Figures are machine-dependent and reported as such.

## Results

All numbers below are from `results/summary.json` (seed 20261227,
run 2026-12-27). CSV detail is in `results/`; figures in `figures/`.

### Simulated session and order book (50,000 ticks)

| Quantity | Value |
|---|---|
| Session VWAP / TWAP | 99.07 / 98.98 |
| Mean quoted spread | 5.02 bps |
| Open/close volume vs. midday | 2.21× |
| Realized session volatility | 1.51% |
| Bipower session volatility | 1.40% |
| Jump share of realized variance | 14.8% |
| Walk-the-book slippage, buy 2,000 shares | 4.14 bps vs. mid |

### Dynamic hedge ratio (true beta range 0.55–1.70, scored on obs. 2,000–6,000)

Process noise selected on the first 2,000 observations:
q_slope = 3×10⁻⁹ (innovation log-likelihood 12,787.9, the grid maximum).

| Estimator | RMSE to true beta |
|---|---|
| **Kalman filter (local linear trend)** | **0.0284** |
| Rolling OLS, window 50 | 0.0376 |
| Rolling OLS, window 100 | 0.0507 |
| Rolling OLS, window 250 | 0.1172 |
| Rolling OLS, window 500 | 0.2216 |

![Kalman beta tracking](figures/kalman_beta.svg)

*Figure 1. True beta path (simulation) versus Kalman filter and
100-observation rolling OLS estimates. The OLS estimate lags every
turn; the slope state lets the filter anticipate drift.*

### Intraday 99% VaR backtest (19,500 scored forecasts, 195 expected exceedances)

| Model | Exceedances | Rate | Kupiec LR | p-value |
|---|---|---|---|---|
| Parametric (normal, EWMA vol) | 361 | 1.85% | 114.10 | 1.2×10⁻²⁶ |
| **Filtered historical simulation** | **205** | **1.05%** | **0.51** | **0.48** |

The normal model is rejected decisively: Student-t innovations make
the true 99% tail materially heavier than σ z₀.₉₉, and EWMA volatility
alone cannot repair a wrong tail shape. FHS keeps the empirical tail
shape and is not rejected. At the end of the sample (EWMA volatility
0.071% per minute), parametric VaR/ES are 0.166%/0.190% versus FHS
0.193%/0.254%.

![VaR backtest](figures/var_backtest.svg)

*Figure 2. One-step-ahead 99% VaR forecasts against realized losses,
with FHS exceedances marked. Both forecasts widen in volatility
clusters; only the FHS level matches the tail.*

### Optimal execution

Efficient frontier (analytic; first-interval share shows front-loading):

| λ (1/$) | κ (/day) | E[shortfall] (bps) | Std. dev. (bps) | First interval |
|---|---|---|---|---|
| 0 | 0.00 | 14.47 | 114.36 | 1.28% |
| 1×10⁻⁷ | 1.42 | 15.10 | 101.57 | 2.03% |
| 3×10⁻⁷ | 2.45 | 17.81 | 86.13 | 3.14% |
| 1×10⁻⁶ | 4.48 | 26.88 | 64.84 | 5.58% |
| 3×10⁻⁶ | 7.76 | 43.14 | 48.27 | 9.47% |
| 1×10⁻⁵ | 14.16 | 74.90 | 34.22 | 16.61% |
| 3×10⁻⁵ | 24.53 | 125.78 | 24.20 | 26.99% |

Simulated shortfall (4,000 paths, common random numbers) versus
analytic moments:

| Schedule | Sim. mean (bps) | Sim. std (bps) | Analytic mean | Analytic std |
|---|---|---|---|---|
| TWAP | 14.69 | 111.72 | 14.47 | 114.36 |
| VWAP (U-shaped profile) | 15.61 | 107.97 | 15.43 | 110.65 |
| Almgren–Chriss λ=10⁻⁷ | 15.16 | 99.27 | 15.10 | 101.57 |
| Almgren–Chriss λ=10⁻⁶ | 26.51 | 63.78 | 26.88 | 64.84 |
| Almgren–Chriss λ=10⁻⁵ | 74.54 | 34.06 | 74.90 | 34.22 |

Closed-form versus numerical optimum: maximum absolute per-interval
trade difference is 0.18 shares at λ=10⁻⁷, 7.43 shares at λ=10⁻⁶, and
207.36 shares at λ=10⁻⁵ (0.02% of the 1,000,000-share order), with
objective values agreeing to within 10⁻⁶ relative — the residual is
optimizer tolerance in a flat objective, and it is reported rather
than hidden.

![Execution trajectories and frontier](figures/execution.svg)

*Figure 3. Left: Almgren–Chriss remaining-inventory trajectories by
risk aversion (λ=0 is TWAP). Right: the expected-shortfall /
shortfall-volatility efficient frontier.*

### Latency benchmark (200,000 ticks, development machine)

| Quantity | Value |
|---|---|
| Throughput | 25,494 ticks/second |
| Per-tick latency p50 / p95 / p99 | 32.8 µs / 47.8 µs / 146.2 µs |
| Mean per-tick latency | 38.9 µs |

These are CPython numbers on one machine, useful as an order of
magnitude for a Python streaming layer, not as a hardware claim.

## Reproducibility

```bash
pip install -r requirements.txt
python scripts/run_all.py     # regenerates results/ and figures/
python -m pytest tests -q     # 45 tests
```

`run_all.py` is the single reproduction command: it regenerates every
number, CSV, and figure in this README from the fixed seed. The test
suite (45 tests) covers analytic cases — Almgren–Chriss trades summing
to X, the risk-neutral limit equal to TWAP, Kalman recovery of a
constant beta, incremental VWAP equal to batch VWAP, bipower variation
below realized variance under jumps, Kupiec statistics at known
values, ES ≥ VaR, and simulated shortfall matching analytic moments.

## Repository layout

```
src/realtime_quant_risk_engine/
  simulator.py       seeded tick / order-book / factor / GARCH simulation
  microstructure.py  microprice, imbalance, walk-the-book, Kyle lambda
  online_stats.py    Welford, VWAP/TWAP, EWMA vol, realized/bipower var
  kalman.py          local-linear-trend beta filter, rolling OLS, RMSE
  risk.py            parametric & FHS VaR/ES, streaming engine, Kupiec test
  execution.py       Almgren-Chriss closed form, numeric check, shortfall sim
  benchmark.py       per-tick latency / throughput of the full stack
scripts/run_all.py   one-command reproduction
tests/               pytest suite (45 tests)
results/             summary.json + CSV tables from the headline run
figures/             figures generated by run_all.py
```

## Limitations

- **Synthetic data only.** The simulator is a controlled test bed with
  known ground truth, not a calibration to any real instrument or
  venue. Estimator rankings (Kalman over rolling OLS, FHS over
  parametric) are demonstrated under the simulated dynamics — smooth
  beta drift, GARCH clustering, Student-t tails — and would need
  re-validation on real data before any production use.
- **No live feed or venue connectivity.** Ticks are generated in
  process; there is no exchange protocol, network stack, or order
  routing. Latency figures therefore exclude I/O and are
  machine-dependent CPython measurements.
- **Impact parameters are illustrative.** η, γ, and ε are chosen to
  produce realistic shortfall magnitudes, not estimated from execution
  data. The Almgren–Chriss model itself assumes linear impact and
  arithmetic Brownian prices; real impact is nonlinear, transient,
  and state-dependent.
- **Single-asset risk.** VaR/ES are for one position with no portfolio
  aggregation, liquidity horizon adjustment, or margin model. The
  Kupiec test checks unconditional coverage only; exceedance
  independence (Christoffersen) is not tested.
- **Known observation noise.** The Kalman filter is given the true
  idiosyncratic variance; in practice R (and Q) must be estimated,
  which adds a layer of uncertainty the RMSE figures do not reflect.

## References

- Almgren, R., & Chriss, N. (2001). Optimal execution of portfolio
  transactions. *Journal of Risk*, 3(2), 5–39.
- Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and bipower
  variation with stochastic volatility and jumps. *Journal of
  Financial Econometrics*, 2(1), 1–37.
- Barone-Adesi, G., Giannopoulos, K., & Vosper, L. (1999). VaR without
  correlations for portfolios of derivative securities. *Journal of
  Futures Markets*, 19(5), 583–602.
- Kalman, R. E. (1960). A new approach to linear filtering and
  prediction problems. *Journal of Basic Engineering*, 82(1), 35–45.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk
  measurement models. *Journal of Derivatives*, 3(2), 73–84.
- Kyle, A. S. (1985). Continuous auctions and insider trading.
  *Econometrica*, 53(6), 1315–1335.
- J.P. Morgan / Reuters (1996). *RiskMetrics — Technical Document*
  (4th ed.). EWMA volatility forecasting.
- Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2001).
  The distribution of realized exchange rate volatility. *Journal of
  the American Statistical Association*, 96(453), 42–55.
- Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State
  Space Methods* (2nd ed.). Oxford University Press. Local linear
  trend models and innovation likelihood.

## Citation

```bibtex
@software{khubaib_realtime_quant_risk_engine_2026,
  author  = {Khubaib, Ahmed},
  title   = {Real-Time Quantitative Risk Engine},
  year    = {2026},
  version = {0.1.0},
  note    = {Streaming risk estimators, Kalman dynamic hedge ratio,
             intraday VaR/ES backtesting, and Almgren-Chriss optimal
             execution on seeded synthetic data}
}
```

MIT — see `LICENSE`.
